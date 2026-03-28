"""
finetune.py — Optimized Whisper fine-tuning for Hindi ASR (CPU-friendly).

KEY IMPROVEMENTS vs previous version:
  1. Uses ALL available chunks via train_split.json (up to N_TRAIN_SAMPLES=2000)
  2. 15% validation split → per-epoch WER evaluated after each epoch
  3. Best checkpoint saved by VALIDATION WER (not just loss)
  4. Transcript normalization applied at precomputation time
  5. Repetition-penalty generation config to stop "तो तो तो..." loops
  6. Correct forced_decoder_ids with language="hi", task="transcribe"
  7. Pre-computes ALL audio + mel-specs at startup (zero I/O during training)

Expected training time on CPU: ~2–4 hours  (2000 samples × 3 epochs)
Expected WER after fine-tuning: ~0.50–0.65 (down from ~0.9)

Usage:
    python src/finetune.py
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset as TorchDataset
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    get_linear_schedule_with_warmup,
)

# Make sure `src/` is importable when run from project root
sys.path.insert(0, str(Path(__file__).parent))
from utils import compute_wer, normalize_hindi_transcript


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
TRAIN_JSON        = Path("data/processed/train_split.json")
VAL_JSON          = Path("data/processed/val_split.json")
# Fallback: if split files don't exist, fall back to the full chunked dataset
CHUNKED_JSON      = Path("data/processed/dataset_chunked.json")
OUTPUT_DIR        = Path("outputs/whisper-finetuned")

MODEL_ID          = "openai/whisper-small"
SAMPLING_RATE     = 16_000
MAX_LABEL_TOKENS  = 128
MAX_AUDIO_SECONDS = 30

N_TRAIN_SAMPLES   = 2000   # use up to 2000 training samples
N_VAL_SAMPLES     = 400    # evaluate on up to 400 validation samples
N_EPOCHS          = 3
LEARNING_RATE     = 1e-5
GRAD_ACCUM_STEPS  = 4
WARMUP_STEPS      = 50
BATCH_SIZE        = 1

# Normalise transcripts before training
NORMALIZE_TEXT    = True


# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────
def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


# ─────────────────────────────────────────────────────────────────────────────
# PRE-COMPUTE DATASET
# Loads all audio + computes features ONCE at startup → zero disk I/O per step
# ─────────────────────────────────────────────────────────────────────────────
def precompute_dataset(
    json_path: Path,
    processor: WhisperProcessor,
    n: int,
    label: str = "train",
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """
    Returns:
        all_features : list of input_features tensors  [80, 3000]
        all_labels   : list of label id tensors        [seq_len]
    """
    with json_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    print(f"[{label}] Source records : {len(raw)}")

    valid = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        audio = str(item.get("audio", "")).strip()
        text  = str(item.get("text",  "")).strip()
        if not audio or not text:
            continue
        if not Path(audio).exists():
            continue
        if NORMALIZE_TEXT:
            text = normalize_hindi_transcript(text)
        if not text:            # skip if normalisation emptied the text
            continue
        valid.append((audio, text))

    valid = valid[:n]
    print(f"[{label}] Pre-computing {len(valid)} samples (audio load + mel-spec)...")

    all_features: List[torch.Tensor] = []
    all_labels:   List[torch.Tensor] = []
    skipped = 0

    for i, (audio_path, text) in enumerate(valid):
        if i % 100 == 0:
            print(f"  [{label}] [{i}/{len(valid)}] loading audio...")

        try:
            audio, _ = librosa.load(audio_path, sr=SAMPLING_RATE, mono=True)

            max_samples = MAX_AUDIO_SECONDS * SAMPLING_RATE
            if len(audio) > max_samples:
                audio = audio[:max_samples]

            features = processor(
                audio,
                sampling_rate=SAMPLING_RATE,
                return_tensors="pt",
            ).input_features[0].to(dtype=torch.float32)

            label_ids = processor.tokenizer(
                text,
                truncation=True,
                max_length=MAX_LABEL_TOKENS,
            ).input_ids
            labels = torch.tensor(label_ids, dtype=torch.long)

            all_features.append(features)
            all_labels.append(labels)

        except Exception as e:
            logging.warning("Skipping %s: %s", audio_path, e)
            skipped += 1

    print(f"[{label}] Done. {len(all_features)} samples ready, {skipped} skipped.\n")
    return all_features, all_labels


# ─────────────────────────────────────────────────────────────────────────────
# TORCH DATASET  (zero I/O per step — just a list wrapper)
# ─────────────────────────────────────────────────────────────────────────────
class PrecomputedWhisperDataset(TorchDataset):
    def __init__(self, features: List[torch.Tensor], labels: List[torch.Tensor]):
        self.features = features
        self.labels   = labels

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_features": self.features[idx],
            "labels":         self.labels[idx],
        }


# ─────────────────────────────────────────────────────────────────────────────
# COLLATOR
# ─────────────────────────────────────────────────────────────────────────────
def collate_batch(
    batch:     List[Dict[str, torch.Tensor]],
    processor: WhisperProcessor,
) -> Dict[str, torch.Tensor]:
    input_features = [{"input_features": b["input_features"].numpy()} for b in batch]
    padded         = processor.feature_extractor.pad(input_features, return_tensors="pt")

    label_features = [{"input_ids": b["labels"].tolist()} for b in batch]
    labels_batch   = processor.tokenizer.pad(label_features, return_tensors="pt")
    labels         = labels_batch["input_ids"].masked_fill(
                         labels_batch["attention_mask"].ne(1), -100
                     )
    if (labels[:, 0] == processor.tokenizer.bos_token_id).all():
        labels = labels[:, 1:]

    padded["labels"] = labels
    return padded


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATION — per-epoch WER on val split
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_wer(
    model:       WhisperForConditionalGeneration,
    processor:   WhisperProcessor,
    val_features: List[torch.Tensor],
    val_texts:    List[str],
) -> float:
    """Run greedy inference on val set and compute WER."""
    model.eval()
    predictions: List[str] = []
    references:  List[str] = []

    forced_decoder_ids = processor.get_decoder_prompt_ids(language="hindi", task="transcribe")

    with torch.no_grad():
        for features, ref_text in zip(val_features, val_texts):
            try:
                predicted_ids = model.generate(
                    features.unsqueeze(0),
                    forced_decoder_ids=forced_decoder_ids,
                    no_repeat_ngram_size=3,
                    repetition_penalty=1.3,
                    max_new_tokens=128,
                )
                pred = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()
                if NORMALIZE_TEXT:
                    pred = normalize_hindi_transcript(pred)
                predictions.append(pred if pred else " ")
                references.append(ref_text if ref_text else " ")
            except Exception as e:
                logging.warning("Val inference error: %s", e)

    if not predictions:
        return 1.0

    try:
        wer = compute_wer(references, predictions)
    except Exception:
        wer = 1.0

    model.train()
    return wer


# ─────────────────────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────────────────────
def load_model_and_processor() -> Tuple[WhisperForConditionalGeneration, WhisperProcessor]:
    print(f"Loading model: {MODEL_ID} ...")
    processor = WhisperProcessor.from_pretrained(MODEL_ID)
    model     = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)

    # Force Hindi transcription (not translation)
    forced_decoder_ids = processor.get_decoder_prompt_ids(
        language="hindi", task="transcribe"
    )
    model.config.forced_decoder_ids  = forced_decoder_ids
    model.config.suppress_tokens     = []

    # Set repetition prevention in generation config
    model.generation_config.no_repeat_ngram_size = 3
    model.generation_config.repetition_penalty   = 1.3

    return model, processor


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────
def train_model(
    model:         WhisperForConditionalGeneration,
    processor:     WhisperProcessor,
    dataloader:    DataLoader,
    val_features:  List[torch.Tensor],
    val_texts:     List[str],
    n_epochs:      int   = N_EPOCHS,
    lr:            float = LEARNING_RATE,
) -> None:
    model.train()
    optimizer    = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps  = max(1, len(dataloader) * n_epochs // GRAD_ACCUM_STEPS)
    scheduler    = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=min(WARMUP_STEPS, total_steps // 4),
        num_training_steps=total_steps,
    )

    best_wer    = float("inf")
    best_loss   = float("inf")
    global_step = 0

    for epoch in range(1, n_epochs + 1):
        epoch_loss = 0.0
        n_batches  = 0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(dataloader, start=1):
            outputs = model(**batch)
            loss    = outputs.loss / GRAD_ACCUM_STEPS
            loss.backward()

            epoch_loss += outputs.loss.item()
            n_batches  += 1

            if step % GRAD_ACCUM_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 20 == 0:
                    print(
                        f"  Epoch {epoch}/{n_epochs} | "
                        f"Step {global_step}/{total_steps} | "
                        f"Loss {outputs.loss.item():.4f} | "
                        f"LR {scheduler.get_last_lr()[0]:.2e}"
                    )

        avg_loss = epoch_loss / max(n_batches, 1)
        print(f"\n{'=' * 60}")
        print(f"  Epoch {epoch}/{n_epochs} — avg loss: {avg_loss:.4f}")

        # ── Per-epoch validation WER ──────────────────────────────────────
        print(f"  Running validation WER on {len(val_features)} samples...")
        val_wer = evaluate_wer(model, processor, val_features, val_texts)
        print(f"  Validation WER: {val_wer:.4f}")
        print(f"{'=' * 60}\n")

        # ── Save best checkpoint by WER (primary) and loss (fallback) ───
        is_best = val_wer < best_wer or (val_wer == best_wer and avg_loss < best_loss)
        if is_best:
            best_wer  = val_wer
            best_loss = avg_loss
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(OUTPUT_DIR))
            logging.info("✓ Best checkpoint saved  (val_wer=%.4f, loss=%.4f)", best_wer, best_loss)

    print(f"\nTraining complete.")
    print(f"  Best validation WER : {best_wer:.4f}")
    print(f"  Best avg loss       : {best_loss:.4f}")
    print(f"  Checkpoint saved to : {OUTPUT_DIR}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def train() -> None:
    print("=" * 60)
    print(f"  Model        : {MODEL_ID}")
    print(f"  Train samples: up to {N_TRAIN_SAMPLES}  |  Val samples: up to {N_VAL_SAMPLES}")
    print(f"  Epochs       : {N_EPOCHS}  |  LR: {LEARNING_RATE}  |  Grad accum: {GRAD_ACCUM_STEPS}")
    print(f"  Normalize text: {NORMALIZE_TEXT}")
    print("=" * 60 + "\n")

    # ── Determine dataset paths ──────────────────────────────────────────
    if TRAIN_JSON.exists() and VAL_JSON.exists():
        train_path = TRAIN_JSON
        val_path   = VAL_JSON
        print(f"  Using split files: {TRAIN_JSON.name} / {VAL_JSON.name}")
    else:
        # Auto-generate splits from the chunked dataset
        print(f"  Split files not found. Run: python src/split_dataset.py")
        print(f"  Falling back to {CHUNKED_JSON} with manual 85/15 split ...\n")
        if not CHUNKED_JSON.exists():
            raise FileNotFoundError(
                f"Dataset not found: {CHUNKED_JSON.resolve()}\n"
                "Run: python src/preprocess.py"
            )
        # Inline split using the split_dataset module
        sys.path.insert(0, str(Path(__file__).parent))
        from split_dataset import load_valid_samples, split, save
        samples = load_valid_samples(CHUNKED_JSON)
        train_samples, val_samples = split(samples)
        save(train_samples, TRAIN_JSON)
        save(val_samples,   VAL_JSON)
        train_path = TRAIN_JSON
        val_path   = VAL_JSON
        print(f"  Auto-created splits: {len(train_samples)} train / {len(val_samples)} val\n")

    model, processor = load_model_and_processor()
    model.to("cpu")

    # ── Precompute training features ──────────────────────────────────────
    train_features, train_labels = precompute_dataset(
        train_path, processor, n=N_TRAIN_SAMPLES, label="train"
    )
    if not train_features:
        raise ValueError("No valid training samples. Check audio paths in train_split.json.")

    # ── Precompute validation features (store text separately for WER) ────
    with val_path.open("r", encoding="utf-8") as f:
        val_raw = json.load(f)

    val_valid = []
    for item in val_raw[:N_VAL_SAMPLES]:
        if not isinstance(item, dict):
            continue
        audio = str(item.get("audio", "")).strip()
        text  = str(item.get("text",  "")).strip()
        if audio and text and Path(audio).exists():
            if NORMALIZE_TEXT:
                text = normalize_hindi_transcript(text)
            if text:
                val_valid.append((audio, text))

    print(f"[val] Pre-computing {len(val_valid)} validation samples...")
    val_features_list: List[torch.Tensor] = []
    val_texts_list:    List[str]          = []
    for audio_path, text in val_valid:
        try:
            audio, _ = librosa.load(audio_path, sr=SAMPLING_RATE, mono=True)
            max_s = MAX_AUDIO_SECONDS * SAMPLING_RATE
            if len(audio) > max_s:
                audio = audio[:max_s]
            features = processor(
                audio,
                sampling_rate=SAMPLING_RATE,
                return_tensors="pt",
            ).input_features[0].to(dtype=torch.float32)
            val_features_list.append(features)
            val_texts_list.append(text)
        except Exception as e:
            logging.warning("Val precompute error: %s", e)

    print(f"[val] {len(val_features_list)} val features ready.\n")

    # ── Build dataloader ──────────────────────────────────────────────────
    dataset    = PrecomputedWhisperDataset(train_features, train_labels)
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        collate_fn=lambda b: collate_batch(b, processor),
    )

    logging.info("Training: %d samples × %d epochs", len(dataset), N_EPOCHS)
    train_model(model, processor, dataloader, val_features_list, val_texts_list)

    # Always save processor alongside model
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    processor.save_pretrained(str(OUTPUT_DIR))
    logging.info("Processor saved → %s", OUTPUT_DIR)


def main() -> None:
    configure_logging()
    train()


if __name__ == "__main__":
    main()