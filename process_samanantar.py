from __future__ import annotations

import csv
import hashlib
import json
import html
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq


SOURCE = Path(r"E:\huggingface_datasets\telugu\additional\samanantar\te")
WORKSPACE = Path(r"E:\TeluguLLM")
EXTRACTED = WORKSPACE / "02_extracted" / "huggingface" / "ai4bharat-samanantar" / "te"
TEXT_SHARDS = EXTRACTED / "text_shards"
PAIR_SHARDS = EXTRACTED / "pair_shards"
VERIFICATION = EXTRACTED / "verification"
EVIDENCE = WORKSPACE / "rights" / "evidence" / "ai4bharat-samanantar"
CATALOG = WORKSPACE / "manifests" / "catalog"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    for directory in (EXTRACTED, TEXT_SHARDS, PAIR_SHARDS, VERIFICATION, EVIDENCE, CATALOG):
        directory.mkdir(parents=True, exist_ok=True)
    for stale_shard in TEXT_SHARDS.glob("shard-*.txt"):
        stale_shard.unlink()
    for stale_shard in PAIR_SHARDS.glob("shard-*.jsonl"):
        stale_shard.unlink()
    for stale_output in (EXTRACTED / "telugu.txt", EXTRACTED / "translation_pairs.jsonl"):
        if stale_output.exists():
            stale_output.unlink()

    parquet_files = sorted(SOURCE.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No Parquet files found in {SOURCE}")

    text_output = EXTRACTED / "telugu.txt"
    pairs_output = EXTRACTED / "translation_pairs.jsonl"
    manifest_output = CATALOG / "ai4bharat-samanantar-v1.json"

    checksums = []
    row_count = 0
    text_characters = 0
    text_shard_index = 0
    pair_shard_index = 0
    shard_limit = 100_000
    rows_in_text_shard = shard_limit
    rows_in_pair_shard = shard_limit
    text_handle = None
    pairs_handle = None
    sample_pairs = []

    for parquet_file in parquet_files:
        checksums.append({
            "path": str(parquet_file),
            "sha256": sha256(parquet_file),
            "bytes": parquet_file.stat().st_size,
        })
        parquet = pq.ParquetFile(parquet_file)
        for batch in parquet.iter_batches(
            batch_size=100_000,
            columns=["idx", "src", "tgt"],
        ):
            for row in batch.to_pylist():
                source_text = unicodedata.normalize("NFC", str(row.get("src") or "").strip())
                target_text = unicodedata.normalize("NFC", str(row.get("tgt") or "").strip())
                if not target_text:
                    continue

                if rows_in_text_shard >= shard_limit:
                    if text_handle:
                        text_handle.close()
                    text_handle = (TEXT_SHARDS / f"shard-{text_shard_index:05d}.txt").open(
                        "w", encoding="utf-8", newline="\n"
                    )
                    text_shard_index += 1
                    rows_in_text_shard = 0
                text_handle.write(target_text + "\n")
                rows_in_text_shard += 1

                record = {
                    "source": source_text,
                    "target": target_text,
                    "index": row["idx"],
                    "source_language": "en",
                    "target_language": "te",
                    "rights_id": "ai4bharat-samanantar-v1",
                }
                if rows_in_pair_shard >= shard_limit:
                    if pairs_handle:
                        pairs_handle.close()
                    pairs_handle = (PAIR_SHARDS / f"shard-{pair_shard_index:05d}.jsonl").open(
                        "w", encoding="utf-8", newline="\n"
                    )
                    pair_shard_index += 1
                    rows_in_pair_shard = 0
                pairs_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                rows_in_pair_shard += 1

                if len(sample_pairs) < 200 and (row_count < 40 or row_count % 100_000 == 0):
                    sample_pairs.append(record)
                row_count += 1
                text_characters += len(target_text)

    if text_handle:
        text_handle.close()
    if pairs_handle:
        pairs_handle.close()

    evidence = [
        "https://huggingface.co/datasets/ai4bharat/samanantar",
        "https://huggingface.co/datasets/ai4bharat/samanantar/raw/main/README.md",
        "https://creativecommons.org/licenses/by-nc/4.0/",
    ]
    (EVIDENCE / "evidence.md").write_text(
        "# ai4bharat/samanantar evidence\n\n"
        "License: Creative Commons Attribution-NonCommercial 4.0 International (CC-BY-NC-4.0).\n\n"
        "Recorded evidence:\n\n"
        + "\n".join(f"- {url}" for url in evidence)
        + "\n\nStatus: approved for noncommercial use only. "
        "Commercial use is not approved.\n",
        encoding="utf-8",
    )

    sample_output = VERIFICATION / "samanantar-pairs-samples.jsonl"
    with sample_output.open("w", encoding="utf-8", newline="\n") as handle:
        for record in sample_pairs:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    sample_rows = "".join(
        "<li><strong>English:</strong> "
        f"{html.escape(record['source'][:500])}<br><strong>Telugu:</strong> "
        f"{html.escape(record['target'][:500])}</li>"
        for record in sample_pairs
    )
    preview_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Samanantar Telugu verification</title>
  <style>
    body{{font:16px/1.6 system-ui,sans-serif;max-width:1000px;margin:auto;padding:24px;color:#172033}}
    li{{margin-bottom:18px;border-bottom:1px solid #e4e8ef;padding-bottom:12px}}
  </style>
</head>
<body>
  <h1>Samanantar Telugu verification samples</h1>
  <p>License: CC-BY-NC-4.0. {row_count:,} Telugu-English pairs in 100,000-record shards.</p>
  <ol>{sample_rows}</ol>
</body>
</html>
"""
    (VERIFICATION / "preview.html").write_text(preview_html, encoding="utf-8")

    with (WORKSPACE / "checks" / "ai4bharat-samanantar.sha256").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        for item in checksums:
            handle.write(f"{item['sha256']}  {item['path']}\n")

    manifest = {
        "source_id": "ai4bharat-samanantar",
        "source_name": "ai4bharat/samanantar",
        "source_root": str(SOURCE.parent),
        "source_type": "parallel-corpus",
        "language": "te",
        "rights_status": "approved",
        "commercial_use": False,
        "license_name": "CC-BY-NC-4.0",
        "license_url": "https://creativecommons.org/licenses/by-nc/4.0/",
        "source_url": "https://huggingface.co/datasets/ai4bharat/samanantar",
        "revision": "ead34c5b22a0354d350e7dfdd6aece7df5a48f37",
        "downloaded_at": "2026-12-23",
        "checksum": str(WORKSPACE / "checks" / "ai4bharat-samanantar.sha256"),
        "allowed_activities": [
            "pretraining",
            "tokenizer",
            "sft",
            "preference",
            "rl",
            "evaluation",
        ],
        "allowed_commercial_activities": [],
        "processing_status": "extracting",
        "notes": "Noncommercial Telugu parallel-corpus extraction only. Do not include in commercial training.",
        "extraction": {
            "format": "parquet",
            "input_files": len(parquet_files),
            "text_shard_directory": str(TEXT_SHARDS),
            "pair_shard_directory": str(PAIR_SHARDS),
            "text_shards": text_shard_index,
            "pair_shards": pair_shard_index,
            "lines_per_shard": shard_limit,
            "verification_samples": str(sample_output),
            "verification_preview": str(VERIFICATION / "preview.html"),
            "row_count": row_count,
            "text_characters": text_characters,
            "normalization": "NFC",
            "deduplicated": False,
            "split": None,
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with manifest_output.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    print(json.dumps({
        "source": manifest["source_name"],
        "license": manifest["license_name"],
        "row_count": row_count,
        "text_characters": text_characters,
        "manifest": str(manifest_output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
