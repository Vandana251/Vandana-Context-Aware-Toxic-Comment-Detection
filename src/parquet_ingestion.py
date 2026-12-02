"""Parquet ingestion and data-leakage audit utilities for google/civil_comments."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import pyarrow.parquet as pq

PARQUET_SPLITS = {
    "train": [
        "train-00000-of-00002.parquet",
        "train-00001-of-00002.parquet",
    ],
    "validation": ["validation-00000-of-00001.parquet"],
    "test": ["test-00000-of-00001.parquet"],
}

EXPECTED_COLUMNS = [
    "text",
    "toxicity",
    "severe_toxicity",
    "obscene",
    "threat",
    "insult",
    "identity_attack",
    "sexual_explicit",
]


def load_local_parquet_splits(data_dir: str | Path) -> Dict[str, pd.DataFrame]:
    """Read official Civil Comments Parquet shards directly via PyArrow/pandas.

    Args:
        data_dir: Directory containing the downloaded Hugging Face Parquet files.

    Returns:
        Dictionary mapping 'train', 'validation', and 'test' to DataFrames.
    """
    base = Path(data_dir)
    splits: Dict[str, pd.DataFrame] = {}
    for split, filenames in PARQUET_SPLITS.items():
        frames = []
        for fname in filenames:
            fpath = base / fname
            if not fpath.exists():
                raise FileNotFoundError(
                    f"Missing Parquet shard: {fpath}. "
                    "Download from https://huggingface.co/datasets/google/civil_comments/tree/main/data"
                )
            table = pq.read_table(fpath)
            frames.append(table.to_pandas())
        splits[split] = pd.concat(frames, ignore_index=True)
    return splits


def load_via_huggingface(cache_dir: str | Path | None = None) -> Dict[str, pd.DataFrame]:
    """Load google/civil_comments via Hugging Face datasets and convert splits to pandas."""
    from datasets import load_dataset

    ds = load_dataset("google/civil_comments", cache_dir=str(cache_dir) if cache_dir else None)
    return {split: ds[split].to_pandas() for split in ("train", "validation", "test")}


def add_binary_target(df: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Derive binary toxicity target (toxicity >= threshold) while preserving continuous score."""
    out = df.copy()
    out["target"] = (out["toxicity"] >= threshold).astype(int)
    return out


def audit_split_quality(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Inspect nulls, exact duplicates, and exact-text overlap across splits."""
    val_texts = set(val_df["text"].dropna())
    test_texts = set(test_df["text"].dropna())
    eval_texts = val_texts | test_texts

    summary = {
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "train_null_text": int(train_df["text"].isna().sum()),
        "train_exact_row_duplicates": int(train_df.duplicated().sum()),
        "train_exact_text_duplicates": int(train_df["text"].duplicated().sum()),
        "train_val_text_overlap": int(train_df["text"].isin(val_texts).sum()),
        "train_test_text_overlap": int(train_df["text"].isin(test_texts).sum()),
        "train_eval_union_overlap": int(train_df["text"].isin(eval_texts).sum()),
    }
    report = pd.DataFrame(
        [{"Check": k, "Value": v} for k, v in summary.items()]
    )
    return report, summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Inspect local google/civil_comments Parquet files."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Path to directory containing official Parquet files.",
    )
    args = parser.parse_args()

    data = load_local_parquet_splits(args.data_dir)
    for name, frame in data.items():
        print(f"{name}: shape={frame.shape}, columns={list(frame.columns)}")
    report, _ = audit_split_quality(data["train"], data["validation"], data["test"])
    print("\nLeakage & Quality Audit:")
    print(report.to_string(index=False))
