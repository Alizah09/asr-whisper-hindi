"""
split_dataset.py — Create reproducible train / validation splits.

Reads  : data/processed/dataset_chunked.json
Writes : data/processed/train_split.json   (85 % of samples)
         data/processed/val_split.json     (15 % of samples)

Usage:
    python src/split_dataset.py
    python src/split_dataset.py --val-ratio 0.2   # 80/20 split
    python src/split_dataset.py --seed 123
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

CHUNKED_JSON = Path("data/processed/dataset_chunked.json")
TRAIN_JSON   = Path("data/processed/train_split.json")
VAL_JSON     = Path("data/processed/val_split.json")

DEFAULT_VAL_RATIO = 0.15
DEFAULT_SEED      = 42


def load_valid_samples(json_path: Path) -> list[dict]:
    """Load and filter samples — only keep those whose audio file exists."""
    with json_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    valid = []
    missing = 0
    for item in raw:
        if not isinstance(item, dict):
            continue
        audio = str(item.get("audio", "")).strip()
        text  = str(item.get("text",  "")).strip()
        if not audio or not text:
            continue
        if not Path(audio).exists():
            missing += 1
            continue
        valid.append({"audio": audio, "text": text})

    print(f"  Loaded {len(raw)} records -> {len(valid)} valid  ({missing} audio files missing)")
    return valid


def split(
    samples: list[dict],
    val_ratio: float = DEFAULT_VAL_RATIO,
    seed: int = DEFAULT_SEED,
) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    shuffled = samples[:]
    rng.shuffle(shuffled)
    n_val   = max(1, int(len(shuffled) * val_ratio))
    n_train = len(shuffled) - n_val
    return shuffled[:n_train], shuffled[n_train:]


def save(samples: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train / val split for ASR dataset.")
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)
    parser.add_argument("--seed",      type=int,   default=DEFAULT_SEED)
    args = parser.parse_args()

    print("=" * 55)
    print("  Dataset: Train / Validation Split")
    print("=" * 55)

    if not CHUNKED_JSON.exists():
        raise FileNotFoundError(
            f"Chunked dataset not found: {CHUNKED_JSON}\n"
            "Run preprocessing first: python src/preprocess.py"
        )

    samples = load_valid_samples(CHUNKED_JSON)
    train,  val = split(samples, val_ratio=args.val_ratio, seed=args.seed)

    save(train, TRAIN_JSON)
    save(val,   VAL_JSON)

    total = len(samples)
    print(f"\n  Seed        : {args.seed}")
    print(f"  Val ratio   : {args.val_ratio:.0%}")
    print(f"  Total valid : {total}")
    print(f"  Train       : {len(train):>5}  ({len(train)/total:.1%})  -> {TRAIN_JSON}")
    print(f"  Validation  : {len(val):>5}  ({len(val)/total:.1%})  -> {VAL_JSON}")
    print()

    # Preview first 2 train samples
    print("  First 2 train samples:")
    for i, s in enumerate(train[:2]):
        preview = s['text'][:80].encode('ascii', errors='replace').decode('ascii')
        print(f"    [{i}] {Path(s['audio']).name}")
        print(f"         {preview}")

    print("\n  First 2 val samples:")
    for i, s in enumerate(val[:2]):
        preview = s['text'][:80].encode('ascii', errors='replace').decode('ascii')
        print(f"    [{i}] {Path(s['audio']).name}")
        print(f"         {preview}")

    print("\n  Done.")


if __name__ == "__main__":
    main()
