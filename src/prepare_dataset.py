"""Convert Excel ASR manifest to JSON for downstream download/preprocessing."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence
from urllib.parse import urlparse, urlunparse

import pandas as pd

INPUT_XLSX = Path("data/input/dataset.xlsx")
OUTPUT_JSON = Path("data/input/dataset.json")

COLUMNS: Sequence[str] = (
    "user_id",
    "recording_id",
    "rec_url_gcp",
    "transcription_url_gcp",
    "metadata_url_gcp",
)

STORAGE_PREFIX = "https://storage."
DUPLICATE_STORAGE_FRAGMENT = STORAGE_PREFIX + STORAGE_PREFIX

GCP_STORAGE_BASE = "https://storage.googleapis.com"


def rewrite_url_to_upload_goai(url: str) -> str:
    """
    Map GCS object paths to the ``upload_goai`` layout using the last two path segments
    (folder_id, filename).
    """
    parsed = urlparse(url)
    parts = [segment for segment in (parsed.path or "").split("/") if segment]
    if len(parts) < 2:
        raise ValueError(
            f"URL path must contain folder and filename segments after {GCP_STORAGE_BASE}: {url}"
        )
    folder_id = parts[-2]
    filename = parts[-1]
    new_path = f"/upload_goai/{folder_id}/{filename}"
    return urlunparse(
        (
            "https",
            "storage.googleapis.com",
            new_path,
            "",
            parsed.query,
            parsed.fragment,
        )
    )


def read_excel(path: Path) -> pd.DataFrame:
    """Load the Excel file as a DataFrame."""
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    return pd.read_excel(path)


def clean_url(value: Any) -> str | None:
    """
    Remove repeated ``https://storage.`` if accidentally concatenated in the URL.

    Example: ``https://storage.https://storage.googleapis.com/bucket/file``
    becomes ``https://storage.googleapis.com/bucket/file``.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    url = str(value).strip()
    if not url:
        return None

    # 1) Fix accidental concatenation like:
    #    https://storage.https://storage.googleapis.com/...
    while DUPLICATE_STORAGE_FRAGMENT in url:
        url = url.replace(DUPLICATE_STORAGE_FRAGMENT, STORAGE_PREFIX, 1)

    # 2) Replace www variant(s).
    url = url.replace("https://www.storage.googleapis.com", GCP_STORAGE_BASE)
    url = url.replace("http://www.storage.googleapis.com", GCP_STORAGE_BASE)
    if url.startswith("https://www."):
        url = "https://" + url[len("https://www.") :]
    if url.startswith("http://www."):
        url = "https://" + url[len("http://www.") :]

    # 3) Collapse duplicated base fragments if present.
    while (GCP_STORAGE_BASE + GCP_STORAGE_BASE) in url:
        url = url.replace(GCP_STORAGE_BASE + GCP_STORAGE_BASE, GCP_STORAGE_BASE, 1)

    # 4) Normalize to https://storage.googleapis.com prefix.
    if url.startswith("http://"):
        url = "https://" + url[len("http://") :]

    if not url.startswith(GCP_STORAGE_BASE):
        # Salvage: if the domain appears later in the string, rebuild a canonical URL.
        marker = "storage.googleapis.com"
        pos = url.find(marker)
        if pos == -1:
            raise ValueError(f"URL cannot be normalized to {GCP_STORAGE_BASE}: {url}")
        url = GCP_STORAGE_BASE + url[pos + len(marker) :]

    if not url.startswith(GCP_STORAGE_BASE):
        raise ValueError(f"URL cannot be normalized to {GCP_STORAGE_BASE}: {url}")

    return rewrite_url_to_upload_goai(url)


def select_and_clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only required columns and clean URL fields."""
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
    """Convert to list of dicts with JSON-safe nulls (no NaN)."""
    safe = df.where(pd.notnull(df), None)
    return safe.to_dict(orient="records")


def save_json(records: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


def print_sample(records: List[Dict[str, Any]], n: int = 2) -> None:
    for i, row in enumerate(records[:n]):
        print(f"--- entry {i} ---", file=sys.stderr)
        print(json.dumps(row, indent=2, ensure_ascii=False), file=sys.stderr)


def main() -> None:
    df = read_excel(INPUT_XLSX)
    df = select_and_clean_columns(df)
    print("Sample transformed URL:", df["rec_url_gcp"].iloc[0])
    records = dataframe_to_records(df)
    save_json(records, OUTPUT_JSON)
    print(f"Wrote {len(records)} record(s) to {OUTPUT_JSON}", file=sys.stderr)
    print_sample(records, n=2)


if __name__ == "__main__":
    main()
