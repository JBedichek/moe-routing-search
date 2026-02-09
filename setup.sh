#!/bin/bash
set -e

echo "=== MoE Routing Function Search - Setup ==="

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install torch>=2.0
pip install transformers>=4.30 datasets>=2.14 wandb tqdm

echo ""
echo "=== Setup complete ==="
echo ""
echo "Activate the environment:  source .venv/bin/activate"
echo ""
echo "Quick test (CPU, no data):  python scripts/test_dsl.py"
echo "Run search (GPU + data):    python run_search.py"
echo "Run search (fast test):     python run_search.py --n-candidates 3 --n-steps 500"
echo "With wandb:                 python run_search.py --wandb"
