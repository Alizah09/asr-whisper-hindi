"""
Preprocessing pipeline for Whisper ASR training.

Stage 1 — convert_excel_to_json():
    Reads data/input/dataset.xlsx → data/input/dataset.json
    (URL cleaning / rewriting logic kept from original code.)

Stage 2 — chunk_dataset():
    Reads data/input/dataset.json (long audio + full transcript)
    Splits each sample into 30-second audio chunks with proportional text.
    Writes chunk .wav files to  data/processed/chunks/
    Writes new manifest to      data/processed/dataset_chunked.json

Run both stages:
    python preprocess.py

Run only one stage:
    python preprocess.py --stage excel   # Stage 1 only
    python preprocess.py --stage chunk   # Stage 2 only
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence
from urllib.parse import urlparse, urlunparse

import requests

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

# ─────────────────────────────────────────────────────────────────────────────
# PATHS & CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

INPUT_XLSX        = Path("data/input/dataset.xlsx")
INPUT_JSON        = Path("data/input/dataset.json")      # output of Stage 1 / input of Stage 2
CHUNKED_JSON      = Path("data/processed/dataset_chunked.json")   # NEW — never overwrites INPUT_JSON
CHUNKS_DIR        = Path("data/processed/chunks")
AUDIO_DIR         = Path("data/processed/audio")

SAMPLING_RATE     = 16_000
CHUNK_SEC         = 30
MIN_CHUNK_SEC     = 1

COLUMNS: Sequence[str] = (
    "user_id",
    "recording_id",
    "rec_url_gcp",
    "transcription_url_gcp",
    "metadata_url_gcp",
)

GCP_STORAGE_BASE           = "https://storage.googleapis.com"
STORAGE_PREFIX             = "https://storage."
DUPLICATE_STORAGE_FRAGMENT = STORAGE_PREFIX + STORAGE_PREFIX


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 1 — EXCEL → JSON  (original logic, unchanged)
# ─────────────────────────────────────────────────────────────────────────────

def rewrite_url_to_upload_goai(url: str) -> str:
    """Map GCS object paths to the upload_goai layout using the last two path segments."""
    parsed = urlparse(url)
    parts  = [s for s in (parsed.path or "").split("/") if s]
    if len(parts) < 2:
        raise ValueError(
            f"URL path must contain folder and filename segments after {GCP_STORAGE_BASE}: {url}"
        )
    folder_id = parts[-2]
    filename  = parts[-1]
    new_path  = f"/upload_goai/{folder_id}/{filename}"
    return urlunparse(("https", "storage.googleapis.com", new_path, "", parsed.query, parsed.fragment))


def clean_url(value: Any) -> str | None:
    """Remove repeated https://storage. if accidentally concatenated in the URL."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    url = str(value).strip()
    if not url:
        return None

    while DUPLICATE_STORAGE_FRAGMENT in url:
        url = url.replace(DUPLICATE_STORAGE_FRAGMENT, STORAGE_PREFIX, 1)

    url = url.replace("https://www.storage.googleapis.com", GCP_STORAGE_BASE)
    url = url.replace("http://www.storage.googleapis.com",  GCP_STORAGE_BASE)
    if url.startswith("https://www."):
        url = "https://" + url[len("https://www."):]
    if url.startswith("http://www."):
        url = "https://" + url[len("http://www."):]

    while (GCP_STORAGE_BASE + GCP_STORAGE_BASE) in url:
        url = url.replace(GCP_STORAGE_BASE + GCP_STORAGE_BASE, GCP_STORAGE_BASE, 1)

    if url.startswith("http://"):
        url = "https://" + url[len("http://"):]

    if not url.startswith(GCP_STORAGE_BASE):
        marker = "storage.googleapis.com"
        pos    = url.find(marker)
        if pos == -1:
            raise ValueError(f"URL cannot be normalised to {GCP_STORAGE_BASE}: {url}")
        url = GCP_STORAGE_BASE + url[pos + len(marker):]

    if not url.startswith(GCP_STORAGE_BASE):
        raise ValueError(f"URL cannot be normalised to {GCP_STORAGE_BASE}: {url}")

    return rewrite_url_to_upload_goai(url)


def read_excel(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    return pd.read_excel(path)


def select_and_clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s) in Excel: {', '.join(missing)}. "
            f"Found: {list(df.columns)}"
        )
    out = df.loc[:, list(COLUMNS)].copy()
    for col in ("rec_url_gcp", "transcription_url_gcp", "metadata_url_gcp"):
        out[col] = out[col].map(clean_url)
    return out


def dataframe_to_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    return df.where(pd.notnull(df), None).to_dict(orient="records")


def save_json(records: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


def convert_excel_to_json() -> None:
    """Stage 1: Excel → data/input/dataset.json"""
    print("\n" + "=" * 60)
    print("  STAGE 1 — Excel → JSON")
    print("=" * 60)

    df      = read_excel(INPUT_XLSX)
    df      = select_and_clean_columns(df)
    records = dataframe_to_records(df)
    save_json(records, INPUT_JSON)

    print(f"  Sample URL : {df['rec_url_gcp'].iloc[0]}")
    print(f"  Wrote {len(records)} record(s) → {INPUT_JSON}")

    # preview first 2 entries
    for i, row in enumerate(records[:2]):
        print(f"\n  --- entry {i} ---")
        print("  " + json.dumps(row, indent=4, ensure_ascii=False).replace("\n", "\n  "))


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 2 — CHUNK AUDIO + TRANSCRIPT
# ─────────────────────────────────────────────────────────────────────────────

def split_text_into_parts(text: str, n_parts: int) -> List[str]:
    """
    Divide `text` into exactly `n_parts` approximately equal parts by word count.

    Strategy:
        1. Split into words.
        2. Compute words-per-chunk = ceil(total_words / n_parts).
        3. Slice word list into groups.
        4. Join each group back into a string.

    This is an approximation — it does not use forced alignment — but it is
    proportional to the audio duration for each chunk.
    """
    words = text.split()
    if not words:
        return [""] * n_parts

    words_per_chunk = math.ceil(len(words) / n_parts)
    parts: List[str] = []

    for i in range(n_parts):
        start  = i * words_per_chunk
        end    = start + words_per_chunk
        chunk  = " ".join(words[start:end]).strip()
        parts.append(chunk)

    # Pad with empty strings if we ended up with fewer parts than requested
    while len(parts) < n_parts:
        parts.append("")

    return parts


def chunk_dataset() -> None:
    """
    Stage 2: Load dataset.json → split each long audio + transcript into
    30-second chunks → save to data/processed/dataset_chunked.json.

    NEVER overwrites data/input/dataset.json.
    """
    print("\n" + "=" * 60)
    print("  STAGE 2 — Chunk audio + transcript")
    print("=" * 60)

    # ── load source manifest ──────────────────────────────────────────────
    if not INPUT_JSON.exists():
        raise FileNotFoundError(
            f"Source manifest not found: {INPUT_JSON}\n"
            "Run Stage 1 first (python preprocess.py --stage excel)."
        )

    with INPUT_JSON.open("r", encoding="utf-8") as fh:
        source_records: List[Dict[str, Any]] = json.load(fh)

    if not isinstance(source_records, list) or not source_records:
        raise ValueError("dataset.json must be a non-empty list.")

    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    chunk_size_samples = CHUNK_SEC     * SAMPLING_RATE  # 480 000 samples
    min_chunk_samples  = MIN_CHUNK_SEC * SAMPLING_RATE  # 16 000 samples

    new_samples: List[Dict[str, str]] = []

    for rec_idx, record in enumerate(source_records):

        # ── get URLs from record (Stage 1 output) ────────────────────────
        audio_url          = record.get("rec_url_gcp",          "")
        transcription_url  = record.get("transcription_url_gcp", "")

        if not audio_url or not transcription_url:
            print(f"  [record {rec_idx}] Missing URLs — skipping")
            continue

        # ── download transcription text ───────────────────────────────────
        try:
            response = requests.get(transcription_url, timeout=10)
            response.raise_for_status()
            # transcription_url points to a JSON file — extract the text field
            try:
                payload = response.json()
                # API may return a LIST  → unwrap first element
                if isinstance(payload, list):
                    payload = payload[0] if payload else {}
                # Now payload should be a dict
                if isinstance(payload, dict):
                    transcript = str(
                        payload.get("transcription",
                        payload.get("text",
                        payload.get("transcript", "")))
                    ).strip()
                else:
                    transcript = str(payload).strip()
            except ValueError:
                # fallback: treat raw response as plain text
                transcript = response.text.strip()
        except Exception as e:
            print(f"  [record {rec_idx}] Failed to load transcription: {e}")
            continue

        if not transcript:
            print(f"  [record {rec_idx}] Empty transcript — skipping.")
            continue

        # ── download audio (skip if already on disk) ──────────────────────
        recording_id = record.get("recording_id", f"record_{rec_idx}")
        audio_filename = f"{recording_id}.wav"
        audio_path     = os.path.join(str(AUDIO_DIR), audio_filename)

        if not os.path.exists(audio_path):
            try:
                r = requests.get(audio_url, timeout=20)
                r.raise_for_status()
                with open(audio_path, "wb") as f:
                    f.write(r.content)
                print(f"  [record {rec_idx}] Downloaded audio → {audio_path}")
            except Exception as e:
                print(f"  [record {rec_idx}] Failed to download audio: {e}")
                continue
        else:
            print(f"  [record {rec_idx}] Audio already cached: {audio_path}")

        # ── debug print for first 3 records ──────────────────────────────
        if rec_idx < 3:
            print("\n=== DEBUG SAMPLE ===")
            print("AUDIO:", audio_path)
            print("TEXT:", transcript[:200])

        # ── load audio ───────────────────────────────────────────────────
        audio, sr = librosa.load(audio_path, sr=SAMPLING_RATE, mono=True)
        total_sec  = len(audio) / sr

        print(f"\n  [record {rec_idx}] {Path(audio_path).name}  ({total_sec:.1f} sec)")

        # ── split audio into chunks ───────────────────────────────────────
        audio_chunks: List[np.ndarray] = []
        start = 0
        while start < len(audio):
            chunk = audio[start : start + chunk_size_samples]
            if len(chunk) >= min_chunk_samples:          # ignore < 1 sec
                audio_chunks.append(chunk)
            start += chunk_size_samples

        n_chunks = len(audio_chunks)
        if n_chunks == 0:
            print(f"    No valid chunks produced — skipping.")
            continue

        print(f"    → {n_chunks} chunk(s)")

        # ── split transcript proportionally ──────────────────────────────
        text_parts = split_text_into_parts(transcript, n_chunks)

        # ── save each chunk ───────────────────────────────────────────────
        base_name = Path(audio_path).stem           # e.g. "825780"

        for chunk_idx, (chunk_audio, chunk_text) in enumerate(zip(audio_chunks, text_parts)):
            chunk_text = chunk_text.strip()
            if not chunk_text:                          # skip empty text chunks
                continue

            chunk_filename = f"{base_name}_chunk{chunk_idx:04d}.wav"
            chunk_path     = CHUNKS_DIR / chunk_filename

            # write .wav file
            sf.write(str(chunk_path), chunk_audio, SAMPLING_RATE)

            new_samples.append({
                "audio": str(chunk_path),
                "text":  chunk_text,
            })

    # ── save new manifest (NEVER overwrites INPUT_JSON) ──────────────────
    CHUNKED_JSON.parent.mkdir(parents=True, exist_ok=True)
    with CHUNKED_JSON.open("w", encoding="utf-8") as fh:
        json.dump(new_samples, fh, indent=2, ensure_ascii=False)

    # ── summary ──────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"  Total new samples : {len(new_samples)}")
    print(f"  Saved manifest    : {CHUNKED_JSON}   (original dataset.json untouched)")
    print(f"  Chunk .wav files  : {CHUNKS_DIR}/")
    print(f"{'=' * 60}")

    print("\n  First 3 samples:")
    for i, s in enumerate(new_samples[:3]):
        print(f"\n  [{i}] audio : {s['audio']}")
        print(f"  [{i}] text  : {s['text'][:120]}{'...' if len(s['text']) > 120 else ''}")


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="ASR preprocessing pipeline")
    parser.add_argument(
        "--stage",
        choices=["excel", "chunk", "all"],
        default="all",
        help="Which stage(s) to run (default: all)",
    )
    args = parser.parse_args()

    if args.stage in ("excel", "all"):
        convert_excel_to_json()

    if args.stage in ("chunk", "all"):
        chunk_dataset()


if __name__ == "__main__":
    main()