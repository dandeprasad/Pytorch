from __future__ import annotations

import hashlib
import html
import json
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq


SOURCE = Path(r"E:\Telugu_Ebooks\Telugu_History_Dataset")
WORKSPACE = Path(r"E:\TeluguLLM")
OUTPUT_DIR = WORKSPACE / "02_extracted" / "ebooks" / "telugu-history-public-domain"
TEXT_SHARDS = OUTPUT_DIR / "text_shards"
PROVENANCE_SHARDS = OUTPUT_DIR / "provenance_shards"
VERIFICATION_DIR = OUTPUT_DIR / "verification"
EVIDENCE_DIR = WORKSPACE / "rights" / "evidence" / "telugu-history-public-domain"
CATALOG_DIR = WORKSPACE / "manifests" / "catalog"
SHARD_LIMIT = 100_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    for directory in (
        TEXT_SHARDS, PROVENANCE_SHARDS, VERIFICATION_DIR, EVIDENCE_DIR,
        CATALOG_DIR, WORKSPACE / "checks",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    for stale in TEXT_SHARDS.glob("shard-*.txt"):
        stale.unlink()
    for stale in PROVENANCE_SHARDS.glob("shard-*.jsonl"):
        stale.unlink()

    files = sorted((SOURCE / "data").glob("passages-*.parquet"))
    checksums = [{
        "path": str(path),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
    } for path in files]

    seen_hashes: set[bytes] = set()
    row_count = 0
    kept_rows = 0
    duplicate_rows = 0
    empty_rows = 0
    short_rows = 0
    character_count = 0
    script_counts = {}
    text_shard_index = 0
    provenance_shard_index = 0
    text_shard_rows = 0
    provenance_shard_rows = 0
    text_shard = None
    provenance_shard = None
    samples = []

    for parquet_file in files:
        parquet = pq.ParquetFile(parquet_file)
        for batch in parquet.iter_batches(batch_size=100_000, columns=[
            "passage_id", "source_key", "pdf_page_first", "pdf_page_last",
            "words", "script", "text",
        ]):
            for row in batch.to_pylist():
                row_count += 1
                text = unicodedata.normalize("NFC", str(row.get("text") or "").strip())
                script = str(row.get("script") or "unknown")
                script_counts[script] = script_counts.get(script, 0) + 1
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

                if text_shard_rows >= SHARD_LIMIT:
                    if text_shard:
                        text_shard.close()
                    text_shard = None
                    text_shard_rows = 0
                if text_shard is None:
                    text_shard = (TEXT_SHARDS / f"shard-{text_shard_index:05d}.txt").open(
                        "w", encoding="utf-8", newline="\n"
                    )
                    text_shard_index += 1
                text_shard.write(text + "\n")
                text_shard_rows += 1

                if provenance_shard_rows >= SHARD_LIMIT:
                    if provenance_shard:
                        provenance_shard.close()
                    provenance_shard = None
                    provenance_shard_rows = 0
                if provenance_shard is None:
                    provenance_shard = (PROVENANCE_SHARDS / f"shard-{provenance_shard_index:05d}.jsonl").open(
                        "w", encoding="utf-8", newline="\n"
                    )
                    provenance_shard_index += 1
                record = {
                    "passage_id": row["passage_id"],
                    "source_key": row["source_key"],
                    "pdf_page_first": row["pdf_page_first"],
                    "pdf_page_last": row["pdf_page_last"],
                    "words": row["words"],
                    "script": script,
                    "text": text,
                    "rights_id": "telugu-history-public-domain-v1",
                }
                provenance_shard.write(json.dumps(record, ensure_ascii=False) + "\n")
                provenance_shard_rows += 1

                kept_rows += 1
                character_count += len(text)
                if len(samples) < 200 and (kept_rows <= 40 or kept_rows % 100_000 == 0):
                    samples.append(record)
    if text_shard:
        text_shard.close()
    if provenance_shard:
        provenance_shard.close()

    evidence = (
        "# Telugu History public-domain dataset evidence\n\n"
        "License: CC0 1.0 for the compilation; underlying texts are public domain.\n\n"
        "- https://creativecommons.org/publicdomain/zero/1.0/\n"
        "- Local dataset README: E:\\Telugu_Ebooks\\Telugu_History_Dataset\\README.md\n\n"
        "Commercial use: approved. Provenance and page citations are retained.\n"
    )
    EVIDENCE_DIR.joinpath("evidence.md").write_text(evidence, encoding="utf-8")

    checksum_output = WORKSPACE / "checks" / "telugu-history-public-domain.sha256"
    checksum_output.write_text(
        "".join(f"{item['sha256']}  {item['path']}\n" for item in checksums),
        encoding="utf-8",
    )

    sample_output = VERIFICATION_DIR / "samples.jsonl"
    with sample_output.open("w", encoding="utf-8", newline="\n") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")

    sample_rows = "".join(
        "<li>"
        f"<strong>{html.escape(str(sample['source_key']))}</strong> "
        f"(pages {sample['pdf_page_first']}–{sample['pdf_page_last']}, "
        f"{html.escape(sample['script'])})"
        f"<code>{html.escape(sample['text'][:1000])}</code></li>"
        for sample in samples
    )
    preview_output = VERIFICATION_DIR / "preview.html"
    preview_output.write_text(
        "<!doctype html><html><head><meta charset=\"utf-8\"><meta name=\"viewport\" "
        "content=\"width=device-width,initial-scale=1\"><title>Telugu History verification</title>"
        "<style>body{font:16px/1.6 system-ui,sans-serif;max-width:1000px;margin:auto;padding:24px}"
        "li{margin-bottom:18px}code{display:block;white-space:pre-wrap;background:#f5f7fb;padding:10px}</style>"
        "</head><body><h1>Telugu History public-domain verification</h1>"
        "<p><strong>License: CC0 1.0; underlying public-domain sources.</strong></p>"
        f"<p>{kept_rows:,} passages retained; {duplicate_rows:,} exact duplicates removed.</p>"
        f"<ol>{sample_rows}</ol></body></html>",
        encoding="utf-8",
    )

    manifest = {
        "source_id": "telugu-history-public-domain",
        "source_name": "Telugu History public-domain passages",
        "source_root": str(SOURCE),
        "source_type": "passage-corpus-with-provenance",
        "language": "te",
        "rights_status": "approved",
        "commercial_use": True,
        "license_name": "CC0-1.0",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "source_url": "https://huggingface.co/datasets/opentelugu/telugu-history-public-domain",
        "revision": "2026-12-10",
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
        "notes": "OCR passages with source_key and page provenance. Quality and OCR warnings retained.",
        "extraction": {
            "format": "parquet-passages",
            "input_files": len(files),
            "row_count": row_count,
            "kept_rows": kept_rows,
            "duplicate_rows": duplicate_rows,
            "empty_rows": empty_rows,
            "short_rows": short_rows,
            "characters": character_count,
            "script_counts": script_counts,
            "normalization": "NFC",
            "deduplicated_exact": True,
            "minimum_line_length": 20,
            "text_shard_directory": str(TEXT_SHARDS),
            "text_shard_count": text_shard_index,
            "provenance_shard_directory": str(PROVENANCE_SHARDS),
            "provenance_shard_count": provenance_shard_index,
            "lines_per_shard": SHARD_LIMIT,
            "verification_preview": str(preview_output),
            "embeddings_excluded": True,
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_output = CATALOG_DIR / "telugu-history-public-domain-v1.json"
    manifest_output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "source": manifest["source_name"],
        "rows": row_count,
        "kept": kept_rows,
        "duplicates": duplicate_rows,
        "text_shards": text_shard_index,
        "provenance_shards": provenance_shard_index,
        "manifest": str(manifest_output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
