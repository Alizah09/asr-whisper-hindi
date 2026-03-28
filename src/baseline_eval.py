"""
Evaluate openai/whisper-small on Hindi FLEURS (test split) and report WER.
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from typing import Any, List, Sequence, Tuple, Union

import jiwer
import torch
from datasets import Audio, load_dataset
from tqdm import tqdm
from transformers import pipeline

OUTPUT_CSV = Path("outputs/baseline_predictions.csv")
MODEL_ID = "openai/whisper-small"
DATASET_ID = "google/fleurs"
LANG_CONFIG = "hi_in"
SPLIT = "test"
TARGET_SAMPLE_RATE = 16_000
DEFAULT_BATCH_SIZE = 1


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Baseline WER: Whisper-small on Hindi FLEURS test."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Number of examples per ASR pipeline batch (default: 8).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=OUTPUT_CSV,
        help="Path to write reference/prediction CSV.",
    )
    return parser.parse_args()


def load_fleurs_hi_test() -> Any:
    """Load Hindi (India) FLEURS test split and ensure 16 kHz mono-ready audio."""
    ds = load_dataset(DATASET_ID, LANG_CONFIG, split=SPLIT, streaming=False)
    if "audio" not in ds.column_names:
        raise ValueError(f"Expected 'audio' column, got: {ds.column_names}")
    if "transcription" not in ds.column_names:
        raise ValueError(f"Expected 'transcription' column, got: {ds.column_names}")
    ds = ds.cast_column("audio", Audio(sampling_rate=TARGET_SAMPLE_RATE))
    return ds


def build_asr_pipeline() -> Any:
    """Build Whisper-small ASR pipeline with Hindi transcription settings."""
    asr = pipeline(
        "automatic-speech-recognition",
        model=MODEL_ID,
        device=-1,
    )
    asr.model.config.forced_decoder_ids = None
    asr.model.config.suppress_tokens = []
    return asr


def _flatten_predictions(outputs: Union[List[Any], Dict[str, Any], str]) -> List[str]:
    """Normalize pipeline outputs to a list of prediction strings."""
    if isinstance(outputs, dict):
        text = outputs.get("text")
        if text is None:
            return [""]
        return [str(text)]
    if isinstance(outputs, str):
        return [outputs]
    if isinstance(outputs, list):
        texts: List[str] = []
        for item in outputs:
            if isinstance(item, dict):
                texts.append(str(item.get("text", "")))
            else:
                texts.append(str(item))
        return texts
    return [str(outputs)]


def transcribe_batch(
    asr: Any, audio_batch: Sequence[Dict[str, Any]], batch_size: int
) -> List[str]:
    """
    Run batch ASR; Whisper pipeline accepts list of decoded audio dicts.
    """
    # transformers passes batch_size to the model when given a list
    raw = asr(
        audio_batch,
        batch_size=batch_size,
        generate_kwargs={"max_new_tokens": 128},
    )
    preds = _flatten_predictions(raw)
    if len(preds) != len(audio_batch):
        logging.warning(
            "Prediction count (%s) != batch size (%s); padding/truncating.",
            len(preds),
            len(audio_batch),
        )
    while len(preds) < len(audio_batch):
        preds.append("")
    return preds[: len(audio_batch)]


def evaluate(
    dataset: Any,
    asr: Any,
    batch_size: int,
    output_csv: Path,
) -> Tuple[List[str], List[str], float]:
    """Transcribe full split, collect reference/prediction, compute WER."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    references: List[str] = []
    predictions: List[str] = []
    n = len(dataset)

    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["reference", "prediction"])

        for start in tqdm(
            range(0, n, batch_size),
            desc="Whisper-small on FLEURS hi_in test",
            unit="batch",
        ):
            end = min(start + batch_size, n)
            chunk = dataset.select(range(start, end))
            audio_items = chunk["audio"]
            ref_batch = chunk["transcription"]
            ref_batch = [str(r).strip() if r is not None else "" for r in ref_batch]

            pred_batch = transcribe_batch(asr, audio_items, batch_size=batch_size)

            for ref, pred in zip(ref_batch, pred_batch):
                writer.writerow([ref, pred])
                references.append(ref)
                predictions.append(pred)

    print("\n===== SAMPLE PREDICTIONS =====\n")
    for i in range(len(predictions)):
        print(f"[{i}] PRED: {predictions[i]}")
        print(f"[{i}] REF : {references[i]}\n")

    # jiwer expects lists of strings
    wer_score = jiwer.wer(references, predictions)
    return references, predictions, wer_score


def main() -> None:
    configure_logging()
    args = parse_args()

    logging.info(
        "Loading dataset %s [%s] split=%s",
        DATASET_ID,
        LANG_CONFIG,
        SPLIT,
    )
    dataset = load_fleurs_hi_test()
    dataset = dataset.select(range(5))
    logging.info("Loaded %s examples.", len(dataset))

    logging.info("Loading model %s", MODEL_ID)
    asr = build_asr_pipeline()

    _, _, wer_score = evaluate(dataset, asr, args.batch_size, args.output_csv)

    logging.info("Saved per-sample predictions to %s", args.output_csv)
    print(f"WER (Whisper-small on FLEURS hi_in {SPLIT}): {wer_score:.4f}")


if __name__ == "__main__":
    main()
