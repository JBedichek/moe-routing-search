#!/usr/bin/env python3
"""
Prepare Dataset
===============
Downloads, tokenizes, and saves a fixed-size subset of training data
for efficient reuse across search runs.

Usage:
    python prepare_data.py --n-tokens 100000000 --seq-len 512
"""

import argparse
import numpy as np
import logging
from pathlib import Path
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def prepare_dataset(
    dataset_name: str = "wikitext",
    dataset_config: str = "wikitext-103-v1",
    n_tokens: int = 100_000_000,
    seq_len: int = 512,
    output_dir: str = "data",
    test_split: float = 0.1,
):
    """
    Download, tokenize, and save a fixed-size subset of a dataset.

    Args:
        dataset_name: HuggingFace dataset name
        dataset_config: Dataset configuration
        n_tokens: Total number of tokens to save
        seq_len: Sequence length for chunking
        output_dir: Directory to save processed data
        test_split: Fraction of data to use for test set (default 0.1)
    """
    from datasets import load_dataset
    from transformers import AutoTokenizer

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load tokenizer
    logger.info("Loading GPT-2 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    # Load dataset
    logger.info(f"Loading dataset: {dataset_name}/{dataset_config}")
    dataset = load_dataset(dataset_name, dataset_config, split="train")

    # Tokenize and collect tokens
    logger.info(f"Tokenizing and collecting {n_tokens:,} tokens...")
    all_tokens = []
    total_collected = 0

    for example in tqdm(dataset):
        text = example["text"]
        if not text.strip():  # Skip empty texts
            continue

        # Tokenize
        tokens = tokenizer.encode(text, add_special_tokens=False)
        all_tokens.extend(tokens)
        total_collected += len(tokens)

        if total_collected >= n_tokens:
            all_tokens = all_tokens[:n_tokens]
            break

    logger.info(f"Collected {len(all_tokens):,} tokens")

    # Chunk into sequences
    n_sequences = len(all_tokens) // (seq_len + 1)
    all_tokens = all_tokens[:n_sequences * (seq_len + 1)]

    logger.info(f"Creating {n_sequences:,} sequences of length {seq_len}")

    # Convert to numpy array and reshape
    token_array = np.array(all_tokens, dtype=np.int32)
    token_array = token_array.reshape(n_sequences, seq_len + 1)

    # Split into input_ids and labels (shifted by 1)
    input_ids = token_array[:, :-1]  # (N, seq_len)
    labels = token_array[:, 1:]      # (N, seq_len)

    # Split into train and test sets
    n_test = int(n_sequences * test_split)
    n_train = n_sequences - n_test

    train_input_ids = input_ids[:n_train]
    train_labels = labels[:n_train]
    test_input_ids = input_ids[n_train:]
    test_labels = labels[n_train:]

    logger.info(f"Train sequences: {n_train:,}, Test sequences: {n_test:,}")

    # Save train set
    train_file = output_path / f"tokenized_{dataset_name}_{n_tokens//1_000_000}M_seq{seq_len}_train.npz"
    logger.info(f"Saving train set to {train_file}")
    np.savez_compressed(
        train_file,
        input_ids=train_input_ids,
        labels=train_labels,
        metadata=np.array([{
            'dataset_name': dataset_name,
            'dataset_config': dataset_config,
            'n_tokens': len(all_tokens),
            'n_sequences': n_train,
            'seq_len': seq_len,
            'vocab_size': tokenizer.vocab_size,
            'split': 'train',
        }])
    )

    # Save test set
    test_file = output_path / f"tokenized_{dataset_name}_{n_tokens//1_000_000}M_seq{seq_len}_test.npz"
    logger.info(f"Saving test set to {test_file}")
    np.savez_compressed(
        test_file,
        input_ids=test_input_ids,
        labels=test_labels,
        metadata=np.array([{
            'dataset_name': dataset_name,
            'dataset_config': dataset_config,
            'n_tokens': len(all_tokens),
            'n_sequences': n_test,
            'seq_len': seq_len,
            'vocab_size': tokenizer.vocab_size,
            'split': 'test',
        }])
    )

    logger.info(f"Done! Saved {n_sequences:,} sequences ({len(all_tokens):,} tokens)")
    logger.info(f"Train: {train_input_ids.shape}, Test: {test_input_ids.shape}")
    logger.info(f"Train file size: {train_file.stat().st_size / 1024 / 1024:.1f} MB")
    logger.info(f"Test file size: {test_file.stat().st_size / 1024 / 1024:.1f} MB")

    return train_file, test_file


def main():
    parser = argparse.ArgumentParser(description="Prepare tokenized dataset")
    parser.add_argument("--dataset", type=str, default="wikitext", help="Dataset name")
    parser.add_argument("--dataset-config", type=str, default="wikitext-103-v1", help="Dataset config")
    parser.add_argument("--n-tokens", type=int, default=100_000_000, help="Number of tokens to save")
    parser.add_argument("--seq-len", type=int, default=512, help="Sequence length")
    parser.add_argument("--output-dir", type=str, default="data", help="Output directory")
    parser.add_argument("--test-split", type=float, default=0.1, help="Fraction of data for test set")
    args = parser.parse_args()

    prepare_dataset(
        dataset_name=args.dataset,
        dataset_config=args.dataset_config,
        n_tokens=args.n_tokens,
        seq_len=args.seq_len,
        output_dir=args.output_dir,
        test_split=args.test_split,
    )


if __name__ == "__main__":
    main()
