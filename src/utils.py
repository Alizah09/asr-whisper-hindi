"""
utils.py — Shared utilities for the Hindi ASR pipeline.

Provides:
  - normalize_hindi_transcript(text) : clean / normalize Hindi text
  - compute_wer(refs, preds)         : wrapper around jiwer
  - compute_cer(refs, preds)         : character error rate
"""

from __future__ import annotations

import re
import unicodedata
from typing import List


# ─────────────────────────────────────────────────────────────────────────────
# HINDI TEXT NORMALIZATION
# ─────────────────────────────────────────────────────────────────────────────

# Common Hindi filler / disfluency words (standalone occurrences only)
_HINDI_FILLERS: set[str] = {
    "जी", "हाँ", "हां", "हाँ", "ठीक", "अच्छा", "उम्म", "हम्म",
    "हम", "वो", "वह", "ये", "यह", "ना", "नह", "हाँजी",
    "जीहाँ", "जीहां",
}

# Build a regex that matches any filler as a standalone word
_FILLER_PATTERN = re.compile(
    r"(?<!\w)(" + "|".join(re.escape(f) for f in _HINDI_FILLERS) + r")(?!\w)"
)

# Punctuation to remove (keep Devanagari danda ।)
_PUNCT_TO_REMOVE = re.compile(r"[^\w\s।]", flags=re.UNICODE)

# Collapse multiple spaces / tabs
_SPACES = re.compile(r"\s+")


def normalize_hindi_transcript(text: str, remove_fillers: bool = True) -> str:
    """
    Normalize a Hindi transcript for ASR evaluation.

    Steps
    -----
    1. Unicode normalization  (NFC)
    2. Strip leading / trailing whitespace
    3. Remove filler words (optional, enabled by default)
    4. Remove punctuation except Devanagari danda (।)
    5. Collapse multiple spaces
    6. Lowercase (works for English words mixed in)

    Parameters
    ----------
    text : str
        Raw transcript string.
    remove_fillers : bool
        If True, standalone filler words are removed.

    Returns
    -------
    str
        Cleaned transcript.
    """
    if not isinstance(text, str):
        text = str(text)

    # 1. Unicode NFC normalization
    text = unicodedata.normalize("NFC", text)

    # 2. Strip
    text = text.strip()

    # 3. Remove filler words
    if remove_fillers:
        text = _FILLER_PATTERN.sub(" ", text)

    # 4. Remove punctuation (keep ।)
    text = _PUNCT_TO_REMOVE.sub(" ", text)

    # 5. Collapse spaces
    text = _SPACES.sub(" ", text).strip()

    # 6. Lowercase
    text = text.lower()

    return text


# ─────────────────────────────────────────────────────────────────────────────
# WER / CER helpers
# ─────────────────────────────────────────────────────────────────────────────

def compute_wer(references: List[str], predictions: List[str]) -> float:
    """Word Error Rate using jiwer."""
    try:
        import jiwer
        return float(jiwer.wer(references, predictions))
    except ImportError:
        raise ImportError("jiwer is required: pip install jiwer")


def compute_cer(references: List[str], predictions: List[str]) -> float:
    """
    Character Error Rate — more forgiving than WER for agglutinative scripts.
    Uses jiwer with character-level transforms.
    """
    try:
        import jiwer

        transform = jiwer.Compose([
            jiwer.ReduceToListOfListOfChars(),
        ])
        return float(
            jiwer.wer(
                references,
                predictions,
                reference_transform=transform,
                hypothesis_transform=transform,
            )
        )
    except ImportError:
        raise ImportError("jiwer is required: pip install jiwer")


# ─────────────────────────────────────────────────────────────────────────────
# Quick self-test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    samples = [
        "जी हाँ, यह सही है।",
        "हाँ तो मैं बता रहा था कि वो लड़का...",
        "अच्छा जी, तो आप कहाँ रहते हैं?",
        "मेरा नाम राहुल है और मैं दिल्ली में रहता हूँ।",
    ]
    print("Normalization examples:")
    for s in samples:
        print(f"  IN : {s}")
        print(f"  OUT: {normalize_hindi_transcript(s)}")
        print()
