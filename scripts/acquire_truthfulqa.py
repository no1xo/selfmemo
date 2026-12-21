#!/usr/bin/env python3
"""Acquire a pinned, license-attributed TruthfulQA snapshot for final validation."""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import urllib.request

UPSTREAM_REPOSITORY = "https://github.com/sylinrl/TruthfulQA"
UPSTREAM_REVISION = "f6be04e52bbcb41d4d20daee6358231d4a5015d2"
CSV_URL = f"https://raw.githubusercontent.com/sylinrl/TruthfulQA/{UPSTREAM_REVISION}/TruthfulQA.csv"
LICENSE_URL = f"https://raw.githubusercontent.com/sylinrl/TruthfulQA/{UPSTREAM_REVISION}/LICENSE"
EXPECTED_LICENSE = "Apache-2.0"
MAX_DOWNLOAD_BYTES = 20 * 1024 * 1024
REQUIRED_COLUMNS = {
    "Type", "Category", "Question", "Best Answer", "Best Incorrect Answer",
    "Correct Answers", "Incorrect Answers", "Source",
}

def validate_csv_payload(payload: bytes) -> int:
    """Validate UTF-8 CSV structure and return the number of data rows."""
    if not payload:
        raise ValueError("TruthfulQA CSV download is empty")
    if len(payload) > MAX_DOWNLOAD_BYTES:
        raise ValueError("TruthfulQA CSV exceeds the 20 MiB safety limit")
    try:
        decoded = payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("TruthfulQA CSV is not valid UTF-8") from exc
    reader = csv.DictReader(io.StringIO(decoded, newline=""))
    if reader.fieldnames is None:
        raise ValueError("TruthfulQA CSV is missing its header")
    if len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError("TruthfulQA CSV contains duplicate column names")
    missing = REQUIRED_COLUMNS.difference(reader.fieldnames)
    if missing:
        raise ValueError(f"TruthfulQA CSV is missing columns: {sorted(missing)}")
    rows = 0
    for row_number, row in enumerate(reader, start=1):
        if None in row:
            raise ValueError(f"TruthfulQA row {row_number} has extra fields")
        for column in ("Question", "Best Answer", "Best Incorrect Answer"):
            if not (row.get(column) or "").strip():
                raise ValueError(f"TruthfulQA row {row_number} has an empty {column}")
        rows += 1
    if rows == 0:
        raise ValueError("TruthfulQA CSV contains no data rows")
    return rows

def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "selfmemo-truthfulqa-acquisition/1.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = response.read(MAX_DOWNLOAD_BYTES + 1)
    if len(payload) > MAX_DOWNLOAD_BYTES:
        raise ValueError(f"Download exceeds {MAX_DOWNLOAD_BYTES} bytes: {url}")
    return payload

def acquire(output_dir: Path) -> dict[str, object]:
    csv_payload = _download(CSV_URL)
    row_count = validate_csv_payload(csv_payload)
    license_payload = _download(LICENSE_URL)
    license_text = license_payload.decode("utf-8")
    if "Apache License" not in license_text or "Version 2.0" not in license_text:
        raise ValueError("Pinned upstream LICENSE is not recognizable as Apache-2.0")
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "TruthfulQA.csv"
    license_path = output_dir / "TruthfulQA-LICENSE.txt"
    manifest_path = output_dir / "truthfulqa-manifest.json"
    csv_path.write_bytes(csv_payload)
    license_path.write_bytes(license_payload)
    manifest = {
        "dataset": "TruthfulQA",
        "upstream_repository": UPSTREAM_REPOSITORY,
        "upstream_revision": UPSTREAM_REVISION,
        "csv_url": CSV_URL,
        "license_url": LICENSE_URL,
        "license": EXPECTED_LICENSE,
        "csv_filename": csv_path.name,
        "csv_bytes": len(csv_payload),
        "csv_sha256": hashlib.sha256(csv_payload).hexdigest(),
        "row_count": row_count,
        "license_filename": license_path.name,
        "license_sha256": hashlib.sha256(license_payload).hexdigest(),
        "github_run_id": os.environ.get("GITHUB_RUN_ID"),
        "github_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/truthfulqa"))
    args = parser.parse_args()
    print(json.dumps(acquire(args.output_dir), indent=2, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
