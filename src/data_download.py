import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import ParseResult, urlparse, urlunparse

import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry


DEFAULT_TIMEOUT_SECONDS = 20
DEFAULT_RETRIES = 3


def configure_logging() -> None:
    """Configure process logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def create_retry_session(
    retries: int = DEFAULT_RETRIES,
    backoff_factor: float = 1.0,
) -> requests.Session:
    """Create a requests session with retry support."""
    retry_strategy = Retry(
        total=retries,
        connect=retries,
        read=retries,
        status=retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"HEAD", "GET", "OPTIONS"}),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)

    session = requests.Session()
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def _non_empty_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


GCP_STORAGE_BASE = "https://storage.googleapis.com"


def normalize_gcp_storage_url(url: str) -> str:
    """
    Use canonical ``https://storage.googleapis.com`` (no ``www``, ``https`` only).
    """
    s = url.replace("https://www.storage.googleapis.com", GCP_STORAGE_BASE)
    s = s.replace("http://www.storage.googleapis.com", GCP_STORAGE_BASE)
    s = s.replace("http://storage.googleapis.com", GCP_STORAGE_BASE)
    return s


def _resolve_transcription_url(entry: Dict[str, Any]) -> Optional[str]:
    return _non_empty_str(
        entry.get("transcription_url_gcp")
    ) or _non_empty_str(entry.get("transcription_url"))


def _resolve_metadata_url(entry: Dict[str, Any]) -> Optional[str]:
    return _non_empty_str(
        entry.get("metadata_url_gcp")
    ) or _non_empty_str(entry.get("metadata_url"))


def read_manifest(manifest_path: Path) -> List[Dict[str, str]]:
    """Load and validate JSON manifest entries."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, list):
        raise ValueError("Manifest JSON must be a list of objects.")

    valid_entries: List[Dict[str, str]] = []
    for idx, entry in enumerate(payload):
        if not isinstance(entry, dict):
            logging.warning("Skipping entry at index %s: not an object.", idx)
            continue

        user_id = _non_empty_str(entry.get("user_id"))
        recording_id = _non_empty_str(entry.get("recording_id"))
        rec_url_gcp = _non_empty_str(entry.get("rec_url_gcp"))
        transcription_url_gcp = _resolve_transcription_url(entry)
        metadata_url_gcp = _resolve_metadata_url(entry)

        if rec_url_gcp is not None:
            rec_url_gcp = normalize_gcp_storage_url(rec_url_gcp)
        if transcription_url_gcp is not None:
            transcription_url_gcp = normalize_gcp_storage_url(transcription_url_gcp)
        if metadata_url_gcp is not None:
            metadata_url_gcp = normalize_gcp_storage_url(metadata_url_gcp)

        missing_id = [
            key
            for key, val in (
                ("user_id", user_id),
                ("recording_id", recording_id),
                ("rec_url_gcp", rec_url_gcp),
            )
            if val is None
        ]
        if missing_id or transcription_url_gcp is None or metadata_url_gcp is None:
            parts: List[str] = []
            if missing_id:
                parts.append(f"missing_or_empty={','.join(missing_id)}")
            if transcription_url_gcp is None:
                parts.append("transcription_url_gcp/transcription_url")
            if metadata_url_gcp is None:
                parts.append("metadata_url_gcp/metadata_url")
            logging.warning(
                "Skipping entry at index %s: %s",
                idx,
                "; ".join(parts),
            )
            continue

        if not (
            rec_url_gcp.startswith(GCP_STORAGE_BASE)
            and transcription_url_gcp.startswith(GCP_STORAGE_BASE)
            and metadata_url_gcp.startswith(GCP_STORAGE_BASE)
        ):
            logging.warning(
                "Skipping entry at index %s: URLs must start with %s",
                idx,
                GCP_STORAGE_BASE,
            )
            continue

        valid_entries.append(
            {
                "user_id": user_id,
                "recording_id": recording_id,
                "rec_url_gcp": rec_url_gcp,
                "transcription_url_gcp": transcription_url_gcp,
                "metadata_url_gcp": metadata_url_gcp,
            }
        )

    return valid_entries


def ensure_directories() -> Dict[str, Path]:
    """Create and return all output directories."""
    base_raw = Path("data") / "raw"
    outputs = Path("outputs")

    dirs = {
        "audio": base_raw / "audio",
        "transcripts": base_raw / "transcripts",
        "metadata": base_raw / "metadata",
        "outputs": outputs,
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def get_extension_from_url(url: str, default_ext: str) -> str:
    """Infer file extension from URL path, with fallback."""
    parsed = urlparse(url)
    suffix = Path(parsed.path).suffix
    if suffix:
        return suffix
    return default_ext


def build_file_paths(entry: Dict[str, str], dirs: Dict[str, Path]) -> Dict[str, Path]:
    """Build destination file paths for a manifest entry."""
    recording_id = str(entry["recording_id"])
    audio_ext = get_extension_from_url(str(entry["rec_url_gcp"]), ".wav")

    return {
        "audio": dirs["audio"] / f"{recording_id}{audio_ext}",
        "transcripts": dirs["transcripts"] / f"{recording_id}.json",
        "metadata": dirs["metadata"] / f"{recording_id}.json",
    }


def normalize_base_netloc(netloc: str) -> str:
    """
    Return netloc without leading www for alternate host attempts.
    Example: www.storage.googleapis.com -> storage.googleapis.com
    """
    if netloc.startswith("www."):
        return netloc[4:]
    return netloc


def generate_candidate_urls(url: str) -> List[str]:
    """
    Generate likely URL variants for broken base-path scenarios.
    Keeps original first, then adds host/path alternatives.
    """
    parsed = urlparse(url)
    if not parsed.scheme or not parsed.netloc:
        return [url]

    candidates: List[str] = [url]
    path = parsed.path or ""
    normalized_netloc = normalize_base_netloc(parsed.netloc)

    # Host variation with/without www.
    if normalized_netloc != parsed.netloc:
        candidates.append(
            urlunparse(
                ParseResult(
                    scheme=parsed.scheme,
                    netloc=normalized_netloc,
                    path=path,
                    params=parsed.params,
                    query=parsed.query,
                    fragment=parsed.fragment,
                )
            )
        )
    elif not parsed.netloc.startswith("www."):
        candidates.append(
            urlunparse(
                ParseResult(
                    scheme=parsed.scheme,
                    netloc=f"www.{parsed.netloc}",
                    path=path,
                    params=parsed.params,
                    query=parsed.query,
                    fragment=parsed.fragment,
                )
            )
        )

    # Trim duplicated slashes in path.
    if "//" in path:
        compact_path = "/" + "/".join(part for part in path.split("/") if part)
        candidates.append(
            urlunparse(
                ParseResult(
                    scheme=parsed.scheme,
                    netloc=parsed.netloc,
                    path=compact_path,
                    params=parsed.params,
                    query=parsed.query,
                    fragment=parsed.fragment,
                )
            )
        )

    # Deduplicate while preserving order.
    deduped: List[str] = []
    seen = set()
    for candidate in candidates:
        if candidate not in seen:
            deduped.append(candidate)
            seen.add(candidate)
    return deduped


def stream_download(
    session: requests.Session,
    url: str,
    destination: Path,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> Tuple[bool, Optional[str]]:
    """Download a file with URL fallback attempts."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    attempts = generate_candidate_urls(url)
    last_error: Optional[str] = None

    for candidate_url in attempts:
        temp_path = destination.with_suffix(destination.suffix + ".part")
        try:
            with session.get(candidate_url, stream=True, timeout=timeout_seconds) as response:
                if response.status_code != 200:
                    last_error = f"HTTP {response.status_code} for {candidate_url}"
                    continue

                with temp_path.open("wb") as file_handle:
                    for chunk in response.iter_content(chunk_size=1024 * 128):
                        if chunk:
                            file_handle.write(chunk)
            temp_path.replace(destination)
            return True, None
        except requests.RequestException as exc:
            last_error = f"Request failed for {candidate_url}: {exc}"
        except OSError as exc:
            last_error = f"File write error for {destination}: {exc}"
            break
        finally:
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass

    return False, last_error or "Unknown download error"


def append_log_rows(log_path: Path, rows: Iterable[Dict[str, str]]) -> None:
    """Append rows to CSV log file, creating header if needed."""
    file_exists = log_path.exists()
    with log_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["recording_id", "status", "error_message"],
        )
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def process_entries(entries: List[Dict[str, str]]) -> None:
    """Process manifest entries and download assets."""
    dirs = ensure_directories()
    log_path = dirs["outputs"] / "download_log.csv"
    session = create_retry_session(retries=DEFAULT_RETRIES)
    log_rows: List[Dict[str, str]] = []

    for entry in tqdm(entries, desc="Downloading ASR assets", unit="recording"):
        recording_id = str(entry.get("recording_id") or "")
        file_paths = build_file_paths(entry, dirs)

        targets = [
            ("audio", str(entry.get("rec_url_gcp") or ""), file_paths["audio"]),
            (
                "transcript",
                str(entry.get("transcription_url_gcp") or ""),
                file_paths["transcripts"],
            ),
            (
                "metadata",
                str(entry.get("metadata_url_gcp") or ""),
                file_paths["metadata"],
            ),
        ]

        all_success = True
        error_messages: List[str] = []

        for target_name, url, out_path in targets:
            if out_path.exists() and out_path.stat().st_size > 0:
                logging.debug("Skipping existing %s for %s", target_name, recording_id)
                continue

            success, error = stream_download(session, url, out_path)
            if not success:
                all_success = False
                error_messages.append(f"{target_name}: {error}")

        log_rows.append(
            {
                "recording_id": recording_id,
                "status": "success" if all_success else "fail",
                "error_message": " | ".join(error_messages),
            }
        )

    append_log_rows(log_path, log_rows)
    logging.info("Download process complete. Log file: %s", log_path)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Download ASR dataset assets from a JSON manifest."
    )
    parser.add_argument(
        "input_file",
        type=Path,
        help="Path to JSON manifest with ASR records.",
    )
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    entries = read_manifest(args.input_file)
    if not entries:
        logging.warning("No valid entries found in manifest. Nothing to download.")
        return
    process_entries(entries)


if __name__ == "__main__":
    main()
