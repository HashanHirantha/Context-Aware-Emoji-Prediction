"""Clean TweetEval (emoji) splits and compute training class weights."""

from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Precompiled regex patterns for reproducible text normalization
MENTION_RE = re.compile(r"@\w+")
URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
# Strip orphaned Unicode variation selectors (e.g. \ufe0f leaked from ❤/☀ in TweetEval) & zero-width chars
INVISIBLE_UNICODE_RE = re.compile(r"[\ufe0e\ufe0f\u200b-\u200d\ufeff]")
ELONGATED_LETTERS_RE = re.compile(r"([A-Za-z])\1{2,}")
ELONGATED_PUNCT_RE = re.compile(r"([!?.])\1{3,}")
WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Clean tweet/chat text while preserving punctuation, casing, and negation cues.

    - Unescapes HTML entities (&amp; -> &)
    - Strips orphaned Unicode variation selectors (\ufe0f/\ufe0e) & zero-width chars (prevents leakage)
    - Normalizes @mentions -> @user and URLs -> http (matches twitter-roberta-base)
    - Collapses 3+ repeated letters to 2 ('sooooo' -> 'soo') and 4+ punctuation to 3
    - Normalizes whitespace
    """
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = INVISIBLE_UNICODE_RE.sub("", text)
    text = MENTION_RE.sub("@user", text)
    text = URL_RE.sub("http", text)
    text = ELONGATED_LETTERS_RE.sub(r"\1\1", text)
    text = ELONGATED_PUNCT_RE.sub(r"\1\1\1", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def clean_split(df: pd.DataFrame, deduplicate: bool = False) -> tuple[pd.DataFrame, dict]:
    """Clean a single split DataFrame and return (cleaned_df, stats)."""
    raw_count = len(df)
    out = df.copy()
    raw_str = out["text"].fillna("").astype(str)
    vs16_leak_rows = int(raw_str.str.contains("\ufe0f", regex=False).sum())

    out["text"] = raw_str.map(clean_text)
    out["label"] = out["label"].astype("int64")

    empty_mask = out["text"].str.len() == 0
    empty_dropped = int(empty_mask.sum())
    out = out[~empty_mask].reset_index(drop=True)

    exact_dups_dropped = 0
    conflicting_texts = int(
        out.groupby("text")["label"].nunique().gt(1).sum()
    )
    if deduplicate:
        before_dedup = len(out)
        out = out.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)
        exact_dups_dropped = before_dedup - len(out)

    stats = {
        "raw_rows": raw_count,
        "vs16_leak_rows_cleaned": vs16_leak_rows,
        "empty_dropped": empty_dropped,
        "exact_duplicates_dropped": exact_dups_dropped,
        "conflicting_label_texts": conflicting_texts,
        "final_rows": len(out),
    }
    return out[["text", "label"]], stats


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    label_map_path = RAW_DIR / "label_map.json"
    if not label_map_path.exists():
        raise FileNotFoundError(
            "Missing data/raw/label_map.json. Run 'python src/data/download.py' first."
        )

    with label_map_path.open("r", encoding="utf-8") as f:
        label_map = json.load(f)

    raw_train = pd.read_parquet(RAW_DIR / "train_raw.parquet")
    raw_val = pd.read_parquet(RAW_DIR / "val_raw.parquet")
    raw_test = pd.read_parquet(RAW_DIR / "test_raw.parquet")

    # Deduplicate train only; keep official validation & test sets intact for fair benchmarking
    train_df, train_stats = clean_split(raw_train, deduplicate=True)
    val_df, val_stats = clean_split(raw_val, deduplicate=False)
    test_df, test_stats = clean_split(raw_test, deduplicate=False)

    # Check text overlap across splits (for transparent EDA reporting)
    train_texts = set(train_df["text"])
    val_texts = set(val_df["text"])
    test_texts = set(test_df["text"])
    overlap_stats = {
        "train_val_unique_text_overlap": len(train_texts & val_texts),
        "train_test_unique_text_overlap": len(train_texts & test_texts),
        "val_test_unique_text_overlap": len(val_texts & test_texts),
    }

    # Save processed parquet splits (Team Contract: columns = text, label)
    train_df.to_parquet(PROCESSED_DIR / "train.parquet", index=False)
    val_df.to_parquet(PROCESSED_DIR / "val.parquet", index=False)
    test_df.to_parquet(PROCESSED_DIR / "test.parquet", index=False)

    # Compute class weights on TRAIN ONLY
    num_classes = len(label_map["id2emoji"])
    classes = np.arange(num_classes)
    y_train = train_df["label"].to_numpy()
    balanced_weights = compute_class_weight(
        class_weight="balanced", classes=classes, y=y_train
    )
    sqrt_weights = np.sqrt(balanced_weights)
    sqrt_weights = sqrt_weights / sqrt_weights.mean()

    counts = train_df["label"].value_counts().sort_index()
    total_train = len(train_df)

    weights_payload = {
        "num_classes": num_classes,
        "id2emoji": label_map["id2emoji"],
        "id2name": label_map["id2name"],
        "train_counts": {str(i): int(counts.get(i, 0)) for i in range(num_classes)},
        "train_percentages": {
            str(i): round(100.0 * int(counts.get(i, 0)) / total_train, 3)
            for i in range(num_classes)
        },
        "class_weights": {
            str(i): round(float(balanced_weights[i]), 6) for i in range(num_classes)
        },
        "sqrt_class_weights": {
            str(i): round(float(sqrt_weights[i]), 6) for i in range(num_classes)
        },
    }

    weights_path = PROCESSED_DIR / "class_weights.json"
    with weights_path.open("w", encoding="utf-8") as f:
        json.dump(weights_payload, f, ensure_ascii=False, indent=2)

    # Length statistics (for Member 2's tokenizer max_length)
    train_word_lens = train_df["text"].str.split().str.len()
    train_char_lens = train_df["text"].str.len()
    length_stats = {
        "word_len_percentiles": {
            "min": int(train_word_lens.min()),
            "p50": float(np.percentile(train_word_lens, 50)),
            "p90": float(np.percentile(train_word_lens, 90)),
            "p95": float(np.percentile(train_word_lens, 95)),
            "p99": float(np.percentile(train_word_lens, 99)),
            "max": int(train_word_lens.max()),
        },
        "char_len_percentiles": {
            "min": int(train_char_lens.min()),
            "p50": float(np.percentile(train_char_lens, 50)),
            "p90": float(np.percentile(train_char_lens, 90)),
            "p95": float(np.percentile(train_char_lens, 95)),
            "p99": float(np.percentile(train_char_lens, 99)),
            "max": int(train_char_lens.max()),
        },
    }

    summary_payload = {
        "splits": {"train": train_stats, "val": val_stats, "test": test_stats},
        "cross_split_overlap": overlap_stats,
        "train_length_stats": length_stats,
        "imbalance_ratio_max_over_min": round(float(counts.max() / counts.min()), 2),
    }
    summary_path = PROCESSED_DIR / "cleaning_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    print("Cleaning complete! Saved processed splits to data/processed/:\n")
    for split_name, st in summary_payload["splits"].items():
        print(
            f"  {split_name:5s}: {st['raw_rows']:,} raw -> {st['final_rows']:,} final "
            f"(empty dropped: {st['empty_dropped']}, exact dups dropped: {st['exact_duplicates_dropped']})"
        )

    print("\nCross-split exact text overlaps (for EDA awareness):")
    for k, v in overlap_stats.items():
        print(f"  - {k}: {v:,}")

    print("\nTrain word-length percentiles (share p95 with Member 2!):")
    for k, v in length_stats["word_len_percentiles"].items():
        print(f"  - {k:3s}: {v}")

    print(f"\nClass imbalance ratio (max/min): {summary_payload['imbalance_ratio_max_over_min']}x")
    print(f"Saved class weights -> {weights_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved cleaning summary -> {summary_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
