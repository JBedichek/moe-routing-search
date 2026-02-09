#!/usr/bin/env python3
"""
MoE Routing Function Search
=============================
Discovers novel routing mechanisms for Mixture-of-Experts networks
by generating random differentiable routing functions from a DSL
and evaluating them via proxy training.

Usage:
    python run_search.py                          # default config
    python run_search.py --config configs/fast.json
    python run_search.py --n-candidates 50 --n-steps 10000
    python run_search.py --wandb                  # enable wandb logging
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from routing_dsl.generator import GeneratorConfig
from evaluation import EvalConfig
from models.moe_transformer import MoETransformerConfig
from search import RoutingSearch, SearchConfig


def setup_logging(level=logging.INFO):
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
        ],
    )


def load_config(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def build_configs(args) -> SearchConfig:
    """Build SearchConfig from CLI args and config file."""
    
    # Start with defaults
    cfg = load_config(args.config) if args.config else load_config("configs/default.json")
    
    # CLI overrides
    search_cfg = cfg.get("search", {})
    gen_cfg = cfg.get("generator", {})
    eval_cfg = cfg.get("evaluation", {})
    model_cfg = cfg.get("model", {})
    
    if args.n_candidates:
        search_cfg["n_candidates"] = args.n_candidates
    if args.n_steps:
        eval_cfg["n_steps"] = args.n_steps
    if args.wandb:
        eval_cfg["use_wandb"] = True
    if args.batch_size:
        eval_cfg["batch_size"] = args.batch_size
    if args.dataset:
        eval_cfg["dataset_name"] = args.dataset
    if args.output_dir:
        search_cfg["output_dir"] = args.output_dir
    if args.seed:
        eval_cfg["seed"] = args.seed
    
    # Build model config
    moe_layers = model_cfg.get("moe_layers", [1, 3, 5])
    model = MoETransformerConfig(
        vocab_size=model_cfg.get("vocab_size", 50257),
        max_seq_len=model_cfg.get("max_seq_len", 512),
        d_model=model_cfg.get("d_model", 384),
        n_heads=model_cfg.get("n_heads", 6),
        n_layers=model_cfg.get("n_layers", 6),
        d_ff=model_cfg.get("d_ff", 1024),
        n_experts=model_cfg.get("n_experts", 8),
        moe_layers=tuple(moe_layers),
        d_router_hidden=model_cfg.get("d_router_hidden", 128),
        top_k=model_cfg.get("top_k", 2),
        dropout=model_cfg.get("dropout", 0.1),
        load_balance_weight=model_cfg.get("load_balance_weight", 0.01),
        router_z_loss_weight=model_cfg.get("router_z_loss_weight", 0.001),
    )
    
    # Build eval config
    evaluation = EvalConfig(
        n_steps=eval_cfg.get("n_steps", 5000),
        batch_size=eval_cfg.get("batch_size", 32),
        seq_len=eval_cfg.get("seq_len", 512),
        lr=eval_cfg.get("lr", 3e-4),
        weight_decay=eval_cfg.get("weight_decay", 0.1),
        warmup_steps=eval_cfg.get("warmup_steps", 200),
        grad_clip=eval_cfg.get("grad_clip", 1.0),
        seed=eval_cfg.get("seed", 42),
        eval_every=eval_cfg.get("eval_every", 500),
        log_every=eval_cfg.get("log_every", 100),
        dataset_name=eval_cfg.get("dataset_name", "wikitext"),
        dataset_config=eval_cfg.get("dataset_config", "wikitext-103-v1"),
        data_dir=eval_cfg.get("data_dir", "data"),
        use_wandb=eval_cfg.get("use_wandb", False),
        wandb_project=eval_cfg.get("wandb_project", "moe-routing-search"),
        log_dir=str(Path(search_cfg.get("output_dir", "search_results")) / "logs"),
        model=model,
    )
    
    # Build generator config
    generator = GeneratorConfig(
        min_depth=gen_cfg.get("min_depth", 2),
        max_depth=gen_cfg.get("max_depth", 5),
        max_binary_ops=gen_cfg.get("max_binary_ops", 2),
        max_total_ops=gen_cfg.get("max_total_ops", 8),
        p_binary=gen_cfg.get("p_binary", 0.25),
        p_branch=gen_cfg.get("p_branch", 0.3),
        forbidden_ops=set(gen_cfg.get("forbidden_ops", [])),
        terminal_ops=gen_cfg.get("terminal_ops"),
    )
    
    return SearchConfig(
        n_candidates=search_cfg.get("n_candidates", 20),
        batch_size=search_cfg.get("batch_size", 5),
        include_baselines=search_cfg.get("include_baselines", True),
        generator_config=generator,
        eval_config=evaluation,
        output_dir=search_cfg.get("output_dir", "search_results"),
        ranking_metric=search_cfg.get("ranking_metric", "best_loss"),
    )


def main():
    parser = argparse.ArgumentParser(description="MoE Routing Function Search")
    parser.add_argument("--config", type=str, default=None, help="Path to config JSON")
    parser.add_argument("--n-candidates", type=int, default=10, help="Number of candidates to evaluate")
    parser.add_argument("--n-steps", type=int, default=600, help="Training steps per candidate")
    parser.add_argument("--batch-size", type=int, default=24, help="Training batch size")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset name")
    parser.add_argument("--output-dir", type=str, default="output", help="Output directory")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--wandb", action="store_true", help="Enable wandb logging")
    parser.add_argument("--debug", action="store_true", help="Debug logging level")
    args = parser.parse_args()
    
    setup_logging(logging.DEBUG if args.debug else logging.INFO)
    
    config = build_configs(args)
    search = RoutingSearch(config)
    results = search.run()
    
    # Print summary
    print(f"\nTop 5 routing functions:")
    for r in results[:5]:
        fp = r.metrics.get("routing_fingerprint", "???")
        test_loss = r.metrics.get("test_loss", float("inf"))
        test_ppl = r.metrics.get("test_perplexity", float("inf"))
        tag = " (baseline)" if r.is_baseline else ""
        print(f"  #{r.rank} [{fp}]{tag}: test_loss={test_loss:.4f} test_ppl={test_ppl:.2f}")
        desc = r.metrics.get("routing_description", "")
        for line in desc.split("\n"):
            print(f"      {line}")


if __name__ == "__main__":
    main()
