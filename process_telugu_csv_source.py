from __future__ import annotations

import csv
import hashlib
import json
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path


SHARD_LIMIT = 100_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    if len(sys.argv) < 5:
        raise SystemExit("Usage: process_telugu_csv_source.py <source-id> <source-name> <source-csv> <text-columns>")

    source_id = sys.argv[1]
    source_name = sys.argv[2]
    source_csv = Path(sys.argv[3])
    text_columns = [item.strip() for item in sys.argv[4].split(",") if item.strip()]
    workspace = Path(r"E:\TeluguLLM")
    output_dir = workspace / "02_extracted" / "huggingface" / source_id / "te"
    shards_dir = output_dir / "shards"
    verification_dir = output_dir / "verification"
    catalog_dir = workspace / "manifests" / "catalog"
    evidence_dir = workspace / "rights" / "evidence" / source_id
    for directory in (shards_dir, verification_dir, catalog_dir, evidence_dir, workspace / "checks"):
        directory.mkdir(parents=True, exist_ok=True)
    for stale in shards_dir.glob("shard-*.txt"):
        stale.unlink()

    source_sha = sha256(source_csv)
    row_count = 0
    kept_lines = 0
    duplicate_lines = 0
    empty_lines = 0
    shard_index = 0
    shard_rows = SHARD_LIMIT
    shard = None
    seen = set()
    samples = []

    with source_csv.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [column for column in text_columns if column not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Missing columns {missing}; found {reader.fieldnames}")

        for row in reader:
            row_count += 1
            pieces = []
            for column in text_columns:
                value = unicodedata.normalize("NFC", str(row.get(column) or "").strip())
                if value:
                    pieces.append(value)
            text = "\n".join(pieces).strip()
            if not text:
                empty_lines += 1
                continue
            if text in seen:
                duplicate_lines += 1
                continue
            seen.add(text)

            if shard_rows >= SHARD_LIMIT:
                if shard:
                    shard.close()
                shard = (shards_dir / f"shard-{shard_index:05d}.txt").open(
                    "w", encoding="utf-8", newline="\n"
                )
                shard_index += 1
                shard_rows = 0
            shard.write(text + "\n")
            shard_rows += 1
            kept_lines += 1
            if len(samples) < 200 and (kept_lines <= 40 or kept_lines % 100_000 == 0):
                samples.append(text[:1000])
            if row_count % 500_000 == 0:
                print(json.dumps({"source": source_name, "rows": row_count, "kept": kept_lines}), flush=True)

    if shard:
        shard.close()

    (evidence_dir / "evidence.md").write_text(
        f"# {source_name} evidence\n\n"
        "Rights status: needs-review. Source license not recorded by this extraction process.\n"
        f"Source file: {source_csv}\n",
        encoding="utf-8",
    )
    sample_text = "\n\n".join(samples)
    (verification_dir / "samples.txt").write_text(sample_text, encoding="utf-8")
    rows_html = "".join(
        f"<li><code>{text.replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')}</code></li>"
        for text in samples
    )
    (verification_dir / "preview.html").write_text(
        "<!doctype html><html><head><meta charset=\"utf-8\"><meta name=\"viewport\" "
        "content=\"width=device-width,initial-scale=1\"><title>Verification</title>"
        "<style>body{font:16px/1.6 system-ui,sans-serif;max-width:1000px;margin:auto;padding:24px}"
        "code{display:block;white-space:pre-wrap;background:#f5f7fb;padding:10px}</style></head>"
        f"<body><h1>{source_name} verification samples</h1>"
        f"<p>Rights: needs-review. {kept_lines:,} records retained; "
        f"{duplicate_lines:,} duplicates removed.</p><ol>{rows_html}</ol></body></html>",
        encoding="utf-8",
    )

    checksum_output = workspace / "checks" / f"{source_id}.sha256"
    checksum_output.write_text(f"{source_sha}  {source_csv}\n", encoding="utf-8")

    manifest = {
        "source_id": source_id,
        "source_name": source_name,
        "source_root": str(source_csv),
        "source_type": "csv",
        "language": "te",
        "rights_status": "needs-review",
        "commercial_use": None,
        "license_name": "",
        "license_url": "",
        "source_url": "",
        "revision": "",
        "downloaded_at": "2026-12-23",
        "checksum": str(checksum_output),
        "allowed_activities": [],
        "allowed_commercial_activities": [],
        "processing_status": "extracting",
        "notes": "Rights must be verified before any training use.",
        "extraction": {
            "format": "csv",
            "text_columns": text_columns,
            "input_rows": row_count,
            "kept_lines": kept_lines,
            "empty_lines": empty_lines,
            "duplicate_lines": duplicate_lines,
            "shard_directory": str(shards_dir),
            "shard_count": shard_index,
            "lines_per_shard": SHARD_LIMIT,
            "verification_preview": str(verification_dir / "preview.html"),
            "normalization": "NFC",
            "deduplicated_exact": True,
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_output = catalog_dir / f"{source_id}-v1.json"
    manifest_output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "source": source_name,
        "rows": row_count,
        "kept": kept_lines,
        "shards": shard_index,
        "manifest": str(manifest_output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
