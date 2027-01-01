"""Download the TweetEval (emoji) dataset from Hugging Face and save raw splits."""

from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path

import pandas as pd
from datasets import load_dataset

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# Clean readable names for plots (avoids missing emoji glyphs in matplotlib on Windows)
FALLBACK_NAMES = {
    "🇺🇸": "US flag",
}


def emoji_to_readable_name(emoji_str: str) -> str:
    """Convert an emoji string to a short readable ASCII name."""
    if emoji_str in FALLBACK_NAMES:
        return FALLBACK_NAMES[emoji_str]
    parts = []
    for ch in emoji_str:
        if ch == "\ufe0f":  # variation selector-16
            continue
        name = unicodedata.name(ch, "")
        if name:
            parts.append(name.lower())
    if not parts:
        return "emoji"
    joined = " ".join(parts)
    if "regional indicator symbol letter u" in joined and "letter s" in joined:
        return "US flag"
    return joined


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading cardiffnlp/tweet_eval (subset='emoji') from Hugging Face...")
    ds = load_dataset("cardiffnlp/tweet_eval", "emoji")

    label_names: list[str] = list(ds["train"].features["label"].names)
    assert len(label_names) == 20, f"Expected 20 emoji classes, got {len(label_names)}"

    id2emoji = {str(i): emoji for i, emoji in enumerate(label_names)}
    id2name = {str(i): emoji_to_readable_name(emoji) for i, emoji in enumerate(label_names)}
    emoji2id = {emoji: i for i, emoji in enumerate(label_names)}

    label_map_path = RAW_DIR / "label_map.json"
    with label_map_path.open("w", encoding="utf-8") as f:
        json.dump(
            {"id2emoji": id2emoji, "id2name": id2name, "emoji2id": emoji2id},
            f,
            ensure_ascii=False,
            indent=2,
        )

    split_mapping = {
        "train": "train_raw.parquet",
        "validation": "val_raw.parquet",
        "test": "test_raw.parquet",
    }

    print("\nSaving raw splits to data/raw/:")
    for hf_split, filename in split_mapping.items():
        df = ds[hf_split].to_pandas()[["text", "label"]]
        out_path = RAW_DIR / filename
        df.to_parquet(out_path, index=False)
        print(f"  - {hf_split:10s} -> {out_path.relative_to(PROJECT_ROOT)} ({len(df):,} rows)")

    print(f"\nSaved label map -> {label_map_path.relative_to(PROJECT_ROOT)}")
    print("\n20 TweetEval Emoji Classes:")
    for idx_str, emoji in id2emoji.items():
        print(f"  {int(idx_str):2d}: {emoji}  ({id2name[idx_str]})")


if __name__ == "__main__":
    main()
