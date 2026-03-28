"""
eval_finetuned.py — Evaluate the fine-tuned Whisper model on Hindi ASR.

KEY IMPROVEMENTS vs previous version:
  1. Evaluates on dataset_chunked.json (not full-length dataset.json)
  2. Uses saved val_split.json if available (held-out set)
  3. Repetition prevention: no_repeat_ngram_size=3, repetition_penalty=1.3
  4. Correct forced_decoder_ids (language="hindi", task="transcribe")
  5. Reports both WER and CER
  6. Saves detailed per-sample CSV to outputs/eval_results.csv
  7. Pretty-prints first N predictions vs references

Usage:
    python src/eval_finetuned.py
    python src/eval_finetuned.py --max-samples 50
    python src/eval_finetuned.py --dataset data/processed/dataset_chunked.json
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import List, Tuple, Dict

import librosa
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

sys.path.insert(0, str(Path(__file__).parent))
from utils import compute_wer, compute_cer, normalize_hindi_transcript


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
MODEL_DIR        = Path("outputs/whisper-finetuned")
VAL_JSON         = Path("data/processed/val_split.json")
CHUNKED_JSON     = Path("data/processed/dataset_chunked.json")
OUTPUT_CSV       = Path("outputs/eval_results.csv")

DEFAULT_MAX_SAMPLES = 50     # evaluate on this many samples (fast check)
SAMPLING_RATE       = 16_000
MAX_AUDIO_SECONDS   = 30
NORMALIZE_TEXT      = True
SHOW_SAMPLES        = 5      # number of PRED/REF pairs to print


# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────
def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


# ─────────────────────────────────────────────────────────────────────────────
# DATASET LOADING
# ─────────────────────────────────────────────────────────────────────────────
def load_samples(path: Path, limit: int) -> List[Dict[str, str]]:
    """Load up to `limit` valid samples from a JSON manifest."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    if not isinstance(payload, list):
        raise ValueError("Dataset JSON must be a list of objects.")

    samples: List[Dict[str, str]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        audio = str(item.get("audio", "")).strip()
        text  = str(item.get("text",  "")).strip()
        if not audio or not text:
            continue
        if not Path(audio).exists():
            logging.warning("Missing audio: %s", audio)
            continue
        samples.append({"audio": audio, "text": text})
        if len(samples) >= limit:
            break

    if not samples:
        raise ValueError(f"No valid samples found in {path}")
    return samples


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────────────────────
def load_model(
    model_dir: Path,
) -> Tuple[WhisperForConditionalGeneration, WhisperProcessor]:
    if not model_dir.exists():
        raise FileNotFoundError(
            f"Model directory not found: {model_dir}\n"
            "Run fine-tuning first: python src/finetune.py"
        )

    print(f"Loading fine-tuned model from: {model_dir}")
    processor = WhisperProcessor.from_pretrained(str(model_dir))
    model     = WhisperForConditionalGeneration.from_pretrained(str(model_dir))
    model.to("cpu")
    model.eval()
    return model, processor


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────────────────────────────────────
def transcribe_sample(
    model:     WhisperForConditionalGeneration,
    processor: WhisperProcessor,
    audio_path: str,
    forced_decoder_ids,
) -> str:
    """Load one audio file and return the model's transcript."""
    y, sr = librosa.load(audio_path, sr=SAMPLING_RATE, mono=True)

    # Trim to max duration
    max_samples = MAX_AUDIO_SECONDS * SAMPLING_RATE
    if len(y) > max_samples:
        y = y[:max_samples]

    input_features = processor(
        y,
        sampling_rate=SAMPLING_RATE,
        return_tensors="pt",
    ).input_features

    with torch.no_grad():
        predicted_ids = model.generate(
            input_features,
            forced_decoder_ids=forced_decoder_ids,
            no_repeat_ngram_size=3,      # prevent "तो तो तो…" loops
            repetition_penalty=1.3,      # penalise repeated tokens
            num_beams=5,                 # beam search for better quality
            max_new_tokens=128,
        )

    pred = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()
    return pred


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATE
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(
    model:     WhisperForConditionalGeneration,
    processor: WhisperProcessor,
    samples:   List[Dict[str, str]],
    output_csv: Path,
) -> Tuple[List[str], List[str]]:
    """Transcribe all samples, save CSV, return (references, predictions)."""
    forced_decoder_ids = processor.get_decoder_prompt_ids(
        language="hindi", task="transcribe"
    )

    references:  List[str] = []
    predictions: List[str] = []

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["audio", "reference", "prediction",
                         "ref_normalised", "pred_normalised"])

        for i, sample in enumerate(samples, start=1):
            audio_path = sample["audio"]
            ref_raw    = sample["text"]

            print(f"  [{i:>3}/{len(samples)}] Transcribing: {Path(audio_path).name}")

            try:
                pred_raw = transcribe_sample(
                    model, processor, audio_path, forced_decoder_ids
                )
            except Exception as e:
                logging.warning("Error on %s: %s", audio_path, e)
                pred_raw = ""

            ref_norm  = normalize_hindi_transcript(ref_raw)  if NORMALIZE_TEXT else ref_raw
            pred_norm = normalize_hindi_transcript(pred_raw) if NORMALIZE_TEXT else pred_raw

            # Use normalised versions for WER; fall back to single space if empty
            references.append(ref_norm  if ref_norm  else " ")
            predictions.append(pred_norm if pred_norm else " ")

            writer.writerow([
                audio_path, ref_raw, pred_raw, ref_norm, pred_norm
            ])

    return references, predictions


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate fine-tuned Whisper on Hindi chunked dataset."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Path to dataset JSON (default: val_split.json, then dataset_chunked.json)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=DEFAULT_MAX_SAMPLES,
        help=f"Max samples to evaluate (default: {DEFAULT_MAX_SAMPLES})",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=MODEL_DIR,
        help=f"Fine-tuned model directory (default: {MODEL_DIR})",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=OUTPUT_CSV,
        help=f"Path for per-sample CSV output (default: {OUTPUT_CSV})",
    )
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()

    # ── Pick dataset ──────────────────────────────────────────────────────
    if args.dataset:
        dataset_path = args.dataset
    elif VAL_JSON.exists():
        dataset_path = VAL_JSON
        print(f"Using held-out val split: {VAL_JSON}")
    else:
        dataset_path = CHUNKED_JSON
        print(f"val_split.json not found — using full chunked dataset: {CHUNKED_JSON}")

    print(f"\n{'=' * 60}")
    print(f"  Evaluation Configuration")
    print(f"{'=' * 60}")
    print(f"  Model     : {args.model_dir}")
    print(f"  Dataset   : {dataset_path}")
    print(f"  Max samples : {args.max_samples}")
    print(f"  Norm text   : {NORMALIZE_TEXT}")
    print(f"  Output CSV  : {args.output_csv}")
    print(f"{'=' * 60}\n")

    # ── Load data ─────────────────────────────────────────────────────────
    samples = load_samples(dataset_path, limit=args.max_samples)
    print(f"Loaded {len(samples)} samples for evaluation.\n")

    # ── Load model ────────────────────────────────────────────────────────
    model, processor = load_model(args.model_dir)

    # ── Run evaluation ────────────────────────────────────────────────────
    print("\n--- Inference ---\n")
    references, predictions = evaluate(model, processor, samples, args.output_csv)

    # ── Metrics ───────────────────────────────────────────────────────────
    wer = compute_wer(references, predictions)
    cer = compute_cer(references, predictions)

    print(f"\n{'=' * 60}")
    print(f"  RESULTS")
    print(f"{'=' * 60}")
    print(f"  Samples evaluated : {len(references)}")
    print(f"  WER               : {wer:.4f}  ({wer*100:.1f}%)")
    print(f"  CER               : {cer:.4f}  ({cer*100:.1f}%)")
    print(f"  CSV saved to      : {args.output_csv}")
    print(f"{'=' * 60}\n")

    # ── Sample predictions ────────────────────────────────────────────────
    n_show = min(SHOW_SAMPLES, len(predictions))
    print(f"First {n_show} Predictions vs References (normalised):\n")
    for idx in range(n_show):
        print(f"  [{idx + 1}] REF : {references[idx]}")
        print(f"  [{idx + 1}] PRED: {predictions[idx]}")
        print()


if __name__ == "__main__":
    main()
