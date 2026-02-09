"""
Search Loop
============
Orchestrates the routing function search:
1. Generate a batch of candidate routing functions
2. Evaluate each via proxy training
3. Rank by performance metrics
4. Log results and maintain a leaderboard

Supports both random search and (future) guided search
via the GNN predictor.
"""

import json
import time
import logging
import os
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field, asdict
from tqdm import tqdm

from routing_dsl.generator import RoutingFunctionGenerator, GeneratorConfig
from routing_dsl.graph import RoutingGraph
from evaluation import ProxyEvaluator, EvalConfig, EvalMetrics

logger = logging.getLogger(__name__)


@dataclass
class SearchConfig:
    """Configuration for the search process."""
    n_candidates: int = 20          # total candidates to evaluate
    batch_size: int = 5             # candidates per batch
    include_baselines: bool = True  # include standard routers as baselines
    generator_config: GeneratorConfig = field(default_factory=GeneratorConfig)
    eval_config: EvalConfig = field(default_factory=EvalConfig)
    output_dir: str = "search_results"
    ranking_metric: str = "test_loss"  # metric to rank candidates by


@dataclass
class SearchResult:
    """Result of evaluating a single routing function."""
    graph: Dict            # serialized RoutingGraph
    metrics: Dict          # serialized EvalMetrics
    rank: int = 0
    is_baseline: bool = False


class RoutingSearch:
    """Main search loop for discovering routing functions."""
    
    def __init__(self, config: SearchConfig):
        self.config = config
        self.generator = RoutingFunctionGenerator(config.generator_config)
        self.evaluator = ProxyEvaluator(config.eval_config)
        self.results: List[SearchResult] = []
        
        # Setup output directory
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "graphs").mkdir(exist_ok=True)
        (self.output_dir / "metrics").mkdir(exist_ok=True)
    
    def run(self) -> List[SearchResult]:
        """Execute the full search loop."""
        logger.info("=" * 60)
        logger.info("Starting Routing Function Search")
        logger.info(f"Candidates: {self.config.n_candidates}")
        logger.info(f"Eval steps per candidate: {self.config.eval_config.n_steps}")
        logger.info("=" * 60)
        
        start_time = time.time()
        
        # Phase 1: Evaluate baselines
        if self.config.include_baselines:
            self._evaluate_baselines()
        
        # Phase 2: Generate and evaluate candidates
        n_remaining = self.config.n_candidates - len(self.results)
        n_batches = (n_remaining + self.config.batch_size - 1) // self.config.batch_size

        # Create overall progress bar for all candidates
        candidate_pbar = tqdm(
            total=n_remaining,
            desc="Evaluating candidates",
            ncols=100,
            initial=0,
        )

        for batch_idx in range(n_batches):
            n_in_batch = min(self.config.batch_size, n_remaining - batch_idx * self.config.batch_size)
            if n_in_batch <= 0:
                break

            logger.info(f"\n--- Batch {batch_idx + 1}/{n_batches} ({n_in_batch} candidates) ---")

            # Generate candidates
            candidates = self.generator.generate_batch(n_in_batch, deduplicate=True)

            # Evaluate each
            for i, graph in enumerate(candidates):
                global_idx = len(self.results) + 1
                candidate_pbar.set_description(
                    f"Candidate {global_idx}/{self.config.n_candidates} [{graph.fingerprint()[:8]}]"
                )
                logger.info(f"\nEvaluating candidate {global_idx}/{self.config.n_candidates}")
                logger.info(graph.describe())

                try:
                    metrics = self.evaluator.evaluate(graph)
                    result = SearchResult(
                        graph=graph.to_dict(),
                        metrics=metrics.to_dict(),
                        is_baseline=False,
                    )
                    self.results.append(result)

                    # Save individual result
                    self._save_result(result, graph.fingerprint())

                    # Update progress bar with test loss
                    candidate_pbar.set_postfix({
                        "test_loss": f"{metrics.test_loss:.4f}",
                        "test_ppl": f"{metrics.test_perplexity:.2f}",
                    })
                    candidate_pbar.update(1)

                except Exception as e:
                    logger.error(f"Failed to evaluate candidate: {e}")
                    candidate_pbar.update(1)
                    continue

        candidate_pbar.close()
        
        # Phase 3: Rank results
        self._rank_results()
        
        # Phase 4: Save final leaderboard
        self._save_leaderboard()
        
        elapsed = time.time() - start_time
        logger.info(f"\nSearch complete in {elapsed / 60:.1f} minutes")
        logger.info(f"Evaluated {len(self.results)} routing functions")
        self._print_leaderboard(top_k=10)
        
        return self.results
    
    def _evaluate_baselines(self):
        """Evaluate standard routing functions as baselines."""
        baselines = [
            ("standard_softmax", RoutingFunctionGenerator.standard_router()),
            ("standard_topk", RoutingFunctionGenerator.standard_topk_router(k=2)),
        ]

        pbar = tqdm(baselines, desc="Evaluating baselines", ncols=100)
        for name, graph in pbar:
            pbar.set_description(f"Baseline: {name}")
            logger.info(f"\nEvaluating baseline: {name}")
            logger.info(graph.describe())

            try:
                metrics = self.evaluator.evaluate(graph)
                result = SearchResult(
                    graph=graph.to_dict(),
                    metrics=metrics.to_dict(),
                    is_baseline=True,
                )
                self.results.append(result)
                self._save_result(result, f"baseline_{name}")
            except Exception as e:
                logger.error(f"Failed to evaluate baseline {name}: {e}")
    
    def _rank_results(self):
        """Rank all results by the configured metric."""
        metric_key = self.config.ranking_metric

        # Sort by metric (lower is better for loss-based metrics)
        lower_is_better = metric_key in ["best_loss", "final_loss", "test_loss", "test_perplexity", "expert_load_std"]
        
        sorted_results = sorted(
            self.results,
            key=lambda r: r.metrics.get(metric_key, float("inf")),
            reverse=not lower_is_better,
        )
        
        for rank, result in enumerate(sorted_results, 1):
            result.rank = rank
        
        self.results = sorted_results
    
    def _save_result(self, result: SearchResult, name: str):
        """Save a single result to disk."""
        path = self.output_dir / "metrics" / f"{name}.json"
        with open(path, "w") as f:
            json.dump({
                "graph": result.graph,
                "metrics": result.metrics,
                "is_baseline": result.is_baseline,
            }, f, indent=2)
    
    def _save_leaderboard(self):
        """Save the full ranked leaderboard."""
        leaderboard = []
        for r in self.results:
            leaderboard.append({
                "rank": r.rank,
                "fingerprint": r.metrics.get("routing_fingerprint", "unknown"),
                "is_baseline": r.is_baseline,
                "test_loss": r.metrics.get("test_loss"),
                "test_perplexity": r.metrics.get("test_perplexity"),
                "best_loss": r.metrics.get("best_loss"),
                "final_train_loss": r.metrics.get("final_loss"),
                "expert_entropy": r.metrics.get("expert_utilization_entropy"),
                "router_params": r.metrics.get("router_param_count"),
                "description": r.metrics.get("routing_description", ""),
            })
        
        path = self.output_dir / "leaderboard.json"
        with open(path, "w") as f:
            json.dump(leaderboard, f, indent=2)
        logger.info(f"Saved leaderboard to {path}")
    
    def _print_leaderboard(self, top_k: int = 10):
        """Print the top-k results."""
        logger.info("\n" + "=" * 80)
        logger.info("LEADERBOARD")
        logger.info("=" * 80)
        
        for r in self.results[:top_k]:
            baseline_tag = " [BASELINE]" if r.is_baseline else ""
            fp = r.metrics.get("routing_fingerprint", "???")
            test_loss = r.metrics.get("test_loss", float("inf"))
            test_ppl = r.metrics.get("test_perplexity", float("inf"))
            best = r.metrics.get("best_loss", float("inf"))
            entropy = r.metrics.get("expert_utilization_entropy", 0)
            params = r.metrics.get("router_param_count", 0)

            logger.info(
                f"  #{r.rank:2d} {fp}{baseline_tag}: "
                f"test_loss={test_loss:.4f} test_ppl={test_ppl:.2f} "
                f"best_train={best:.4f} "
                f"entropy={entropy:.3f} params={params:,}"
            )
        
        logger.info("=" * 80)
