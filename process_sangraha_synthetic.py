from __future__ import annotations

import hashlib
import html
import json
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq


SOURCE = Path(r"E:\huggingface_datasets\telugu\additional\sangraha\synthetic\tel_Telu")
WORKSPACE = Path(r"E:\TeluguLLM")
OUTPUT_DIR = WORKSPACE / "02_extracted" / "huggingface" / "ai4bharat-sangraha-synthetic-telugu"
SHARDS_DIR = OUTPUT_DIR / "shards"
VERIFICATION_DIR = OUTPUT_DIR / "verification"
EVIDENCE_DIR = WORKSPACE / "rights" / "evidence" / "ai4bharat-sangraha"
CATALOG_DIR = WORKSPACE / "manifests" / "catalog"
SHARD_LIMIT = 100_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    for directory in (SHARDS_DIR, VERIFICATION_DIR, EVIDENCE_DIR, CATALOG_DIR, WORKSPACE / "checks"):
        directory.mkdir(parents=True, exist_ok=True)
    for stale in SHARDS_DIR.glob("shard-*.txt"):
        stale.unlink()

    files = sorted(SOURCE.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files found in {SOURCE}")

    seen_hashes: set[bytes] = set()
    row_count = 0
    kept_rows = 0
    duplicate_rows = 0
    empty_rows = 0
    short_rows = 0
    character_count = 0
    shard_index = 0
    shard_rows = 0
    shard = None
    samples = []
    checksums = []

    for parquet_file in files:
        checksums.append({
            "path": str(parquet_file),
            "sha256": sha256(parquet_file),
            "bytes": parquet_file.stat().st_size,
        })
        parquet = pq.ParquetFile(parquet_file)
        for batch in parquet.iter_batches(batch_size=100_000, columns=["doc_id", "text"]):
            for row in batch.to_pylist():
                row_count += 1
                text = unicodedata.normalize("NFC", str(row.get("text") or "").strip())
                if not text:
                    empty_rows += 1
                    continue
                if len(text) < 20:
                    short_rows += 1
                    continue
                text_hash = hashlib.sha1(text.encode("utf-8")).digest()
                if text_hash in seen_hashes:
                    duplicate_rows += 1
                    continue
                seen_hashes.add(text_hash)

                if shard_rows >= SHARD_LIMIT:
                    if shard:
                        shard.close()
                    shard = None
                    shard_rows = 0
                if shard is None:
                    shard = (SHARDS_DIR / f"shard-{shard_index:05d}.txt").open(
                        "w", encoding="utf-8", newline="\n"
                    )
                    shard_index += 1
                shard.write(text + "\n")
                shard_rows += 1
                kept_rows += 1
                character_count += len(text)
                if len(samples) < 200 and (kept_rows <= 40 or kept_rows % 100_000 == 0):
                    samples.append({
                        "doc_id": str(row.get("doc_id") or ""),
                        "text": text[:1000],
                    })
                if row_count % 500_000 == 0:
                    print(json.dumps({"rows": row_count, "kept": kept_rows, "duplicates": duplicate_rows}), flush=True)
    if shard:
        shard.close()

    evidence = (
        "# ai4bharat/sangraha evidence\n\n"
        "License: CC-BY-4.0 Attribution 4.0 International.\n\n"
        "- https://huggingface.co/datasets/ai4bharat/sangraha\n"
        "- https://creativecommons.org/licenses/by/4.0/\n\n"
        "Commercial and noncommercial use: approved with attribution.\n"
    )
    EVIDENCE_DIR.joinpath("evidence.md").write_text(evidence, encoding="utf-8")

    checksum_output = WORKSPACE / "checks" / "ai4bharat-sangraha-synthetic-telugu.sha256"
    checksum_output.write_text(
        "".join(f"{item['sha256']}  {item['path']}\n" for item in checksums),
        encoding="utf-8",
    )

    sample_output = VERIFICATION_DIR / "samples.jsonl"
    with sample_output.open("w", encoding="utf-8", newline="\n") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")

    sample_rows = "".join(
        f"<li><strong>{html.escape(sample['doc_id'])}</strong>"
        f"<code>{html.escape(sample['text'])}</code></li>"
        for sample in samples
    )
    preview_output = VERIFICATION_DIR / "preview.html"
    preview_output.write_text(
        "<!doctype html><html><head><meta charset=\"utf-8\"><meta name=\"viewport\" "
        "content=\"width=device-width,initial-scale=1\"><title>Sangraha Telugu verification</title>"
        "<style>body{font:16px/1.6 system-ui,sans-serif;max-width:1000px;margin:auto;padding:24px}"
        "li{margin-bottom:18px}code{display:block;white-space:pre-wrap;background:#f5f7fb;padding:10px}</style>"
        "</head><body><h1>Sangraha synthetic Telugu verification</h1>"
        "<p><strong>License: CC-BY-4.0.</strong></p>"
        f"<p>{kept_rows:,} rows retained; {duplicate_rows:,} exact duplicates removed.</p>"
        f"<ol>{sample_rows}</ol></body></html>",
        encoding="utf-8",
    )

    manifest = {
        "source_id": "ai4bharat-sangraha-synthetic-telugu",
        "source_name": "ai4bharat/sangraha synthetic Telugu",
        "source_root": str(SOURCE),
        "source_type": "synthetic-monolingual-corpus",
        "language": "te",
        "rights_status": "approved",
        "commercial_use": True,
        "license_name": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "source_url": "https://huggingface.co/datasets/ai4bharat/sangraha",
        "revision": "8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8",
        "downloaded_at": "2026-12-23",
        "checksum": str(checksum_output),
        "allowed_activities": [
            "pretraining",
            "tokenizer",
            "sft",
            "preference",
            "rl",
            "evaluation",
        ],
        "allowed_commercial_activities": [
            "pretraining",
            "tokenizer",
            "sft",
            "preference",
            "rl",
            "evaluation",
        ],
        "processing_status": "ready",
        "notes": "Synthetic Telugu from Sangraha. Retain attribution and document synthetic provenance.",
        "extraction": {
            "format": "parquet",
            "config": "synthetic",
            "input_files": len(files),
            "row_count": row_count,
            "kept_rows": kept_rows,
            "duplicate_rows": duplicate_rows,
            "empty_rows": empty_rows,
            "short_rows": short_rows,
            "characters": character_count,
            "normalization": "NFC",
            "deduplicated_exact": True,
            "minimum_line_length": 20,
            "shard_directory": str(SHARDS_DIR),
            "shard_count": shard_index,
            "lines_per_shard": SHARD_LIMIT,
            "verification_preview": str(preview_output),
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_output = CATALOG_DIR / "ai4bharat-sangraha-synthetic-telugu-v1.json"
    manifest_output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "source": manifest["source_name"],
        "rows": row_count,
        "kept": kept_rows,
        "duplicates": duplicate_rows,
        "shards": shard_index,
        "manifest": str(manifest_output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
