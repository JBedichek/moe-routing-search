# MoE Routing Function Search

Discover novel routing mechanisms for Mixture-of-Experts networks by generating random differentiable routing functions from a domain-specific language (DSL) and evaluating them via proxy training.

## Core Idea

The standard MoE router is `softmax(Wx)` — a linear classifier over experts. But **any differentiable, input-conditioned function** can serve as a routing mechanism. This project defines a DSL of composable tensor operations (projections, activations, logical gates, attention) and searches over the space of valid compositions to find routing functions that outperform the standard approach.

## Architecture

```
routing_dsl/          # DSL definition and random graph generation
  operations.py       # Primitive differentiable ops (sigmoid, AND, OR, projections, ...)
  graph.py            # DAG representation of routing functions
  generator.py        # Random sampling of valid routing graphs
  compiler.py         # Compiles graphs into executable PyTorch modules

models/               # MoE transformer with pluggable routing
  moe_transformer.py  # ~25M param transformer, MoE on alternating layers

evaluation/           # Proxy training evaluation pipeline
  __init__.py         # Train a model with a candidate router, collect metrics

search/               # Search loop orchestration
  __init__.py         # Generate → Evaluate → Rank → Report
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Test the DSL (no GPU or data needed)
python scripts/test_dsl.py

# Run a search (requires GPU + dataset access)
python run_search.py

# With configuration
python run_search.py --n-candidates 50 --n-steps 10000 --wandb
```

## DSL Operations

**Unary**: linear projection, sigmoid, tanh, ReLU, SiLU, layer norm, negation (1-x), learned gating, squaring

**Binary**: element-wise product (AND), probabilistic OR (a+b-ab), addition, concat+project, gated combination, cross-attention

**Terminal (normalization)**: softmax, sparsemax, top-k softmax, Sinkhorn normalization

## Configuration

See `configs/default.json` for all options. Key parameters:

- `model.n_experts`: Number of experts (default: 8)
- `model.d_router_hidden`: Hidden dim for routing computations (default: 128)
- `generator.max_depth`: Maximum routing graph depth (default: 5)
- `evaluation.n_steps`: Proxy training steps per candidate (default: 5000)
