"""
Proxy Evaluator
================
Trains a small MoE transformer with a candidate routing function
for a limited number of steps and collects comprehensive metrics.

The evaluator is designed to be deterministic given the same seed,
so that the only variable between runs is the routing function.
All other hyperparameters, data order, and initialization are controlled.
"""

import torch
import torch.nn as nn
import time
import json
import math
import os
import logging
from pathlib import Path
from typing import Dict, Optional, List, Any, Tuple
from dataclasses import dataclass, field, asdict
from torch.utils.data import DataLoader
from tqdm import tqdm

from routing_dsl.graph import RoutingGraph
from routing_dsl.compiler import compile_routing_graph, CompiledRouter
from models.moe_transformer import MoETransformer, MoETransformerConfig, build_moe_model

logger = logging.getLogger(__name__)


@dataclass
class EvalConfig:
    """Configuration for proxy evaluation."""
    # Training
    n_steps: int = 5000
    batch_size: int = 32
    seq_len: int = 512
    lr: float = 3e-4
    weight_decay: float = 0.1
    warmup_steps: int = 200
    grad_clip: float = 1.0
    seed: int = 42
    
    # Model (defaults for ~25M params)
    model: MoETransformerConfig = field(default_factory=MoETransformerConfig)
    
    # Evaluation frequency
    eval_every: int = 500
    log_every: int = 100
    
    # Dataset
    dataset_name: str = "wikitext"  # "wikitext", "c4", "tinystories"
    dataset_config: str = "wikitext-103-v1"
    data_dir: str = "data"  # Directory with cached tokenized data

    # Logging
    use_wandb: bool = False
    wandb_project: str = "moe-routing-search"
    log_dir: str = "logs"
    
    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class EvalMetrics:
    """Comprehensive metrics from a proxy evaluation run."""
    # Identification
    routing_fingerprint: str = ""
    routing_description: str = ""

    # Final performance (on test set)
    final_loss: float = float("inf")
    final_perplexity: float = float("inf")
    test_loss: float = float("inf")
    test_perplexity: float = float("inf")
    best_loss: float = float("inf")
    best_step: int = 0

    # Training dynamics
    loss_curve: List[float] = field(default_factory=list)
    loss_at_steps: Dict[int, float] = field(default_factory=dict)

    # Router-specific metrics
    expert_utilization_entropy: float = 0.0  # higher = more balanced
    expert_load_std: float = 0.0             # lower = more balanced
    expert_assignment_counts: List[float] = field(default_factory=list)
    router_gradient_norm: float = 0.0

    # Efficiency
    router_param_count: int = 0
    total_param_count: int = 0
    train_time_seconds: float = 0.0
    steps_per_second: float = 0.0

    # Convergence
    converged: bool = False
    convergence_step: int = 0  # step where loss first drops below threshold

    def to_dict(self) -> Dict:
        return asdict(self)


class ProxyEvaluator:
    """Evaluates routing functions by training small proxy models."""
    
    def __init__(self, config: EvalConfig):
        self.config = config
        self.device = torch.device(config.device)
        self._train_dataset_cache = None
        self._test_dataset_cache = None

        # Create log directory
        Path(config.log_dir).mkdir(parents=True, exist_ok=True)
    
    def evaluate(self, routing_graph: RoutingGraph) -> EvalMetrics:
        """
        Evaluate a routing function by training a proxy model.
        
        Args:
            routing_graph: The routing function to evaluate
            
        Returns:
            EvalMetrics with comprehensive results
        """
        metrics = EvalMetrics(
            routing_fingerprint=routing_graph.fingerprint(),
            routing_description=routing_graph.describe(),
        )
        
        # Set deterministic seed
        torch.manual_seed(self.config.seed)
        torch.cuda.manual_seed_all(self.config.seed)
        
        # Compile routing function
        routers = {}
        for layer_idx in self.config.model.moe_layers:
            routers[layer_idx] = compile_routing_graph(
                routing_graph,
                d_model=self.config.model.d_model,
                d_hidden=self.config.model.d_router_hidden,
                n_experts=self.config.model.n_experts,
                top_k=self.config.model.top_k,
            )
        
        # Build model
        model = build_moe_model(self.config.model, routers)
        model = model.to(self.device)

        # Compile model with max-autotune for best performance
        logger.info("Compiling model with torch.compile (mode=max-autotune)...")
        try:
            model = torch.compile(model, mode="max-autotune")
            logger.info("Model compilation successful")
        except Exception as e:
            logger.warning(f"torch.compile failed: {e}. Continuing without compilation.")

        # Record param counts
        param_counts = model.param_count()
        metrics.router_param_count = param_counts["router"]
        metrics.total_param_count = param_counts["total"]
        
        logger.info(
            f"Model params: {param_counts['total']:,} total, "
            f"{param_counts['router']:,} router, "
            f"{param_counts['experts']:,} experts"
        )
        
        # Setup optimizer
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
            betas=(0.9, 0.95),
        )
        
        # Setup LR schedule (cosine with warmup)
        def lr_schedule(step):
            if step < self.config.warmup_steps:
                return step / self.config.warmup_steps
            progress = (step - self.config.warmup_steps) / max(1, self.config.n_steps - self.config.warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_schedule)
        
        # Get train data
        train_dataloader = self._get_dataloader(split='train')
        data_iter = iter(train_dataloader)
        
        # Training loop
        model.train()
        start_time = time.time()

        wandb_run = None
        if self.config.use_wandb:
            try:
                import wandb
                wandb_run = wandb.init(
                    project=self.config.wandb_project,
                    name=f"router_{routing_graph.fingerprint()}",
                    config={
                        "routing": routing_graph.to_dict(),
                        "eval_config": asdict(self.config),
                    },
                )
                logger.info(f"W&B logging enabled: {wandb_run.get_url()}")
            except ImportError:
                logger.warning("wandb not installed, skipping wandb logging")
            except Exception as e:
                logger.warning(f"Failed to initialize wandb: {e}")

        # Create progress bar
        pbar = tqdm(
            range(1, self.config.n_steps + 1),
            desc=f"[{routing_graph.fingerprint()[:8]}] Training",
            ncols=120,
            leave=False,
        )

        for step in pbar:
            # Get batch
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)
            
            input_ids = batch["input_ids"].to(self.device)
            labels = batch["labels"].to(self.device)
            
            # Forward
            outputs = model(input_ids, labels=labels)
            loss = outputs["total_loss"]
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), self.config.grad_clip)
            
            optimizer.step()
            scheduler.step()
            
            # Record metrics
            loss_val = outputs["loss"].item()
            metrics.loss_curve.append(loss_val)
            
            if loss_val < metrics.best_loss:
                metrics.best_loss = loss_val
                metrics.best_step = step
            
            # Logging
            if step % self.config.log_every == 0:
                metrics.loss_at_steps[step] = loss_val
                aux_loss_val = outputs["aux_loss"].item() if isinstance(outputs["aux_loss"], torch.Tensor) else 0.0

                log_dict = {
                    "step": step,
                    "loss": loss_val,
                    "aux_loss": aux_loss_val,
                    "lr": scheduler.get_last_lr()[0],
                    "grad_norm": grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm,
                    "perplexity": math.exp(min(loss_val, 20)),
                }

                # Update progress bar
                pbar.set_postfix({
                    "loss": f"{loss_val:.4f}",
                    "ppl": f"{math.exp(min(loss_val, 20)):.1f}",
                    "best": f"{metrics.best_loss:.4f}",
                    "aux": f"{aux_loss_val:.4f}",
                })

                if wandb_run:
                    wandb_run.log(log_dict)
            
            # Expert utilization analysis
            if step % self.config.eval_every == 0:
                expert_metrics = self._analyze_experts(model, train_dataloader)
                metrics.expert_utilization_entropy = expert_metrics["entropy"]
                metrics.expert_load_std = expert_metrics["load_std"]
                metrics.expert_assignment_counts = expert_metrics["counts"]

                # Router gradient norm
                router_grad_norm = 0.0
                for layer in model.layers:
                    if layer.is_moe:
                        for p in layer.ffn.router.parameters():
                            if p.grad is not None:
                                router_grad_norm += p.grad.norm().item() ** 2
                metrics.router_gradient_norm = math.sqrt(router_grad_norm)

                if wandb_run:
                    wandb_run.log({
                        "expert_entropy": expert_metrics["entropy"],
                        "expert_load_std": expert_metrics["load_std"],
                        "router_grad_norm": metrics.router_gradient_norm,
                    })

        # Close progress bar
        pbar.close()

        # Evaluate on test set
        logger.info("Evaluating on test set...")
        test_dataloader = self._get_dataloader(split='test')
        test_loss = self._evaluate_on_test_set(model, test_dataloader)
        metrics.test_loss = test_loss
        metrics.test_perplexity = math.exp(min(test_loss, 20))
        logger.info(f"Test loss: {test_loss:.4f}, Test perplexity: {metrics.test_perplexity:.2f}")

        # Final metrics (from training)
        elapsed = time.time() - start_time
        metrics.final_loss = loss_val
        metrics.final_perplexity = math.exp(min(loss_val, 20))
        metrics.train_time_seconds = elapsed
        metrics.steps_per_second = self.config.n_steps / elapsed
        
        # Convergence detection (loss below 5.0 = not random)
        for i, l in enumerate(metrics.loss_curve):
            if l < 5.0:
                metrics.converged = True
                metrics.convergence_step = i + 1
                break

        if wandb_run:
            # Log final summary metrics
            wandb_run.log({
                "final/train_loss": metrics.final_loss,
                "final/train_perplexity": metrics.final_perplexity,
                "final/test_loss": metrics.test_loss,
                "final/test_perplexity": metrics.test_perplexity,
                "final/best_loss": metrics.best_loss,
                "final/best_step": metrics.best_step,
                "final/expert_entropy": metrics.expert_utilization_entropy,
                "final/expert_load_std": metrics.expert_load_std,
                "final/router_grad_norm": metrics.router_gradient_norm,
                "final/converged": metrics.converged,
                "final/convergence_step": metrics.convergence_step,
                "final/train_time_seconds": elapsed,
                "final/steps_per_second": metrics.steps_per_second,
            })
            logger.info(f"W&B run finished: {wandb_run.get_url()}")
            wandb_run.finish()
        
        # Save metrics to disk
        self._save_metrics(metrics)
        
        logger.info(
            f"[{routing_graph.fingerprint()}] DONE: "
            f"train_loss={metrics.final_loss:.4f} "
            f"test_loss={metrics.test_loss:.4f} "
            f"test_ppl={metrics.test_perplexity:.2f} "
            f"best_loss={metrics.best_loss:.4f} at step {metrics.best_step} "
            f"expert_entropy={metrics.expert_utilization_entropy:.3f} "
            f"time={elapsed:.1f}s"
        )

        return metrics
    
    @torch.no_grad()
    def _evaluate_on_test_set(self, model: MoETransformer, test_dataloader: DataLoader) -> float:
        """Evaluate model on test set and return average loss."""
        model.eval()

        total_loss = 0.0
        n_batches = 0

        data_iter = iter(test_dataloader)
        # Evaluate on up to 100 batches from test set
        for _ in range(min(100, len(test_dataloader))):
            try:
                batch = next(data_iter)
            except StopIteration:
                break

            input_ids = batch["input_ids"].to(self.device)
            labels = batch["labels"].to(self.device)

            outputs = model(input_ids, labels=labels)
            loss = outputs["loss"].item()
            total_loss += loss
            n_batches += 1

        model.train()

        if n_batches == 0:
            logger.warning("No test batches available for evaluation")
            return float("inf")

        avg_loss = total_loss / n_batches
        return avg_loss

    @torch.no_grad()
    def _analyze_experts(self, model: MoETransformer, dataloader: DataLoader) -> Dict[str, Any]:
        """Analyze expert utilization over a batch of data."""
        model.eval()
        
        total_counts = torch.zeros(self.config.model.n_experts)
        n_batches = 0
        
        data_iter = iter(dataloader)
        for _ in range(min(10, len(dataloader))):  # analyze 10 batches
            try:
                batch = next(data_iter)
            except StopIteration:
                break
            
            input_ids = batch["input_ids"].to(self.device)
            
            # Get router outputs from each MoE layer
            with torch.no_grad():
                # Forward through layers to get representations
                B, S = input_ids.shape
                positions = torch.arange(S, device=self.device).unsqueeze(0)
                x = model.token_emb(input_ids) + model.pos_emb(positions)
                
                for layer in model.layers:
                    if layer.is_moe:
                        h = layer.ln2(x)
                        probs = layer.ffn.router(h)  # (B, S, n_experts)
                        assignments = probs.argmax(dim=-1)  # (B, S)
                        for e in range(self.config.model.n_experts):
                            total_counts[e] += (assignments == e).float().sum().cpu()
                    x = layer(x)
            
            n_batches += 1
        
        model.train()
        
        # Normalize
        total_counts = total_counts / (total_counts.sum() + 1e-8)
        
        # Entropy (max entropy = log(n_experts) for uniform)
        entropy = -(total_counts * (total_counts + 1e-8).log()).sum().item()
        max_entropy = math.log(self.config.model.n_experts)
        normalized_entropy = entropy / max_entropy  # 1.0 = perfectly balanced
        
        return {
            "entropy": normalized_entropy,
            "load_std": total_counts.std().item(),
            "counts": total_counts.tolist(),
        }
    
    def _get_dataloader(self, split: str = 'train') -> DataLoader:
        """Get or create the dataloader for the specified split (train or test)."""
        # Check cache
        if split == 'train' and self._train_dataset_cache is not None:
            return self._train_dataset_cache
        elif split == 'test' and self._test_dataset_cache is not None:
            return self._test_dataset_cache

        # Check for cached tokenized data first
        data_path = Path(self.config.data_dir)
        cached_files = list(data_path.glob(f"tokenized_*_seq{self.config.seq_len}_{split}.npz"))

        if cached_files:
            # Load from cached file
            cached_file = cached_files[0]
            logger.info(f"Loading cached tokenized {split} data from {cached_file}")

            import numpy as np
            data = np.load(cached_file)
            input_ids = torch.from_numpy(data['input_ids']).long()
            labels = torch.from_numpy(data['labels']).long()

            logger.info(f"Loaded {len(input_ids):,} {split} sequences from cache")

            from torch.utils.data import TensorDataset
            dataset = TensorDataset(input_ids, labels)

            class DictWrapper:
                """Wrap TensorDataset to return dicts."""
                def __init__(self, ds, batch_size, shuffle):
                    self.loader = DataLoader(
                        ds,
                        batch_size=batch_size,
                        shuffle=shuffle,
                        drop_last=True,
                        num_workers=2,
                        pin_memory=True,
                    )
                def __iter__(self):
                    for ids, labs in self.loader:
                        yield {"input_ids": ids, "labels": labs}
                def __len__(self):
                    return len(self.loader)

            # Shuffle train but not test
            dataloader = DictWrapper(dataset, self.config.batch_size, shuffle=(split == 'train'))

            # Cache the dataloader
            if split == 'train':
                self._train_dataset_cache = dataloader
            else:
                self._test_dataset_cache = dataloader

            return dataloader

        # Fall back to downloading and tokenizing on-the-fly
        logger.info(f"No cached {split} data found, downloading and tokenizing dataset...")

        try:
            from datasets import load_dataset
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained("gpt2")
            tokenizer.pad_token = tokenizer.eos_token

            logger.info(f"Loading dataset: {self.config.dataset_name}/{self.config.dataset_config}")

            # Load the appropriate split
            hf_split = "test" if split == "test" else "train"

            if self.config.dataset_name == "wikitext":
                dataset = load_dataset(self.config.dataset_name, self.config.dataset_config, split=hf_split)
            elif self.config.dataset_name == "c4":
                # C4 doesn't have a standard test split, use validation
                hf_split = "validation" if split == "test" else "train"
                dataset = load_dataset("allenai/c4", "en", split=hf_split, streaming=True)
            elif self.config.dataset_name == "tinystories":
                # TinyStories validation for test
                hf_split = "validation" if split == "test" else "train"
                dataset = load_dataset("roneneldan/TinyStories", split=hf_split)
            else:
                dataset = load_dataset(self.config.dataset_name, split=hf_split)

            # Tokenize and chunk
            def tokenize_and_chunk(examples):
                tokenized = tokenizer(
                    examples["text"],
                    truncation=True,
                    max_length=self.config.seq_len + 1,
                    padding="max_length",
                    return_tensors="pt",
                )
                input_ids = tokenized["input_ids"]
                return {
                    "input_ids": input_ids[:, :-1],
                    "labels": input_ids[:, 1:],
                }

            dataset = dataset.map(
                tokenize_and_chunk,
                batched=True,
                remove_columns=dataset.column_names if hasattr(dataset, 'column_names') else ["text"],
            )
            dataset.set_format("torch")

            dataloader = DataLoader(
                dataset,
                batch_size=self.config.batch_size,
                shuffle=(split == 'train'),
                num_workers=2,
                pin_memory=True,
                drop_last=True,
            )

            # Cache the dataloader
            if split == 'train':
                self._train_dataset_cache = dataloader
            else:
                self._test_dataset_cache = dataloader

            return dataloader

        except ImportError:
            logger.warning("datasets/transformers not installed, using synthetic data")
            return self._synthetic_dataloader(split=split)
    
    def _synthetic_dataloader(self, split: str = 'train') -> DataLoader:
        """Fallback: synthetic random data for testing without datasets library."""
        from torch.utils.data import TensorDataset

        # Use different sample counts for train vs test
        if split == 'train':
            n_samples = self.config.n_steps * self.config.batch_size
            n_samples = min(n_samples, 50000)  # cap for memory
        else:
            n_samples = min(5000, self.config.batch_size * 100)  # smaller test set

        input_ids = torch.randint(0, self.config.model.vocab_size, (n_samples, self.config.seq_len))
        labels = torch.randint(0, self.config.model.vocab_size, (n_samples, self.config.seq_len))

        dataset = TensorDataset(input_ids, labels)

        class DictWrapper:
            """Wrap TensorDataset to return dicts."""
            def __init__(self, ds, batch_size, shuffle):
                self.loader = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=True)
            def __iter__(self):
                for ids, labs in self.loader:
                    yield {"input_ids": ids, "labels": labs}
            def __len__(self):
                return len(self.loader)

        return DictWrapper(dataset, self.config.batch_size, shuffle=(split == 'train'))
    
    def _save_metrics(self, metrics: EvalMetrics):
        """Save metrics to JSON file."""
        path = Path(self.config.log_dir) / f"eval_{metrics.routing_fingerprint}.json"
        with open(path, "w") as f:
            json.dump(metrics.to_dict(), f, indent=2)
        logger.info(f"Saved metrics to {path}")
