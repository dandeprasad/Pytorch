from __future__ import annotations

import csv
import hashlib
import html
import json
import unicodedata
from datetime import datetime, timezone
from pathlib import Path


SOURCE = Path(r"E:\Telugu_Ebooks\IA_Public_Licensed_Full")
WORKSPACE = Path(r"E:\TeluguLLM")
OUTPUT_DIR = WORKSPACE / "02_extracted" / "ebooks" / "internet-archive"
SHARDS_DIR = OUTPUT_DIR / "shards"
VERIFICATION_DIR = OUTPUT_DIR / "verification"
EVIDENCE_DIR = WORKSPACE / "rights" / "evidence" / "internet-archive-public-licensed"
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
        SHARDS_DIR, VERIFICATION_DIR, EVIDENCE_DIR, CATALOG_DIR,
        WORKSPACE / "checks",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    for stale in SHARDS_DIR.glob("shard-*.txt"):
        stale.unlink()

    eligible_ids = set()
    with (SOURCE / "items.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("Status", "").strip().lower() == "eligible":
                eligible_ids.add(row["Identifier"].strip())

    item_metadata = {}
    with (SOURCE / "manifest.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            identifier = row["Identifier"].strip()
            if identifier not in eligible_ids:
                continue
            license_url = row["LicenseUrl"].strip()
            item_metadata.setdefault(identifier, {
                "title": row["Title"].strip(),
                "license_url": license_url,
                "files": [],
            })

    public_domain_ids = {
        identifier for identifier, metadata in item_metadata.items()
        if "creativecommons.org/publicdomain/" in metadata["license_url"]
    }

    text_files = []
    for identifier in sorted(public_domain_ids):
        item_dir = SOURCE / identifier
        for text_file in sorted(item_dir.rglob("*.txt")):
            text_files.append((identifier, text_file))

    seen_hashes: set[bytes] = set()
    line_count = 0
    kept_lines = 0
    duplicate_lines = 0
    empty_lines = 0
    short_lines = 0
    character_count = 0
    shard_index = 0
    shard_lines = 0
    shard = None
    samples = []
    file_stats = []
    checksum_rows = []

    for identifier, text_file in text_files:
        file_lines = 0
        file_kept = 0
        checksum_rows.append(f"{sha256(text_file)}  {text_file}")
        with text_file.open("r", encoding="utf-8-sig", errors="replace") as handle:
            for raw_line in handle:
                line_count += 1
                file_lines += 1
                line = unicodedata.normalize("NFC", raw_line.strip())
                if not line:
                    empty_lines += 1
                    continue
                if len(line) < 20:
                    short_lines += 1
                    continue
                line_hash = hashlib.sha1(line.encode("utf-8")).digest()
                if line_hash in seen_hashes:
                    duplicate_lines += 1
                    continue
                seen_hashes.add(line_hash)

                if shard_lines >= SHARD_LIMIT:
                    if shard:
                        shard.close()
                    shard = None
                    shard_lines = 0
                if shard is None:
                    shard = (SHARDS_DIR / f"shard-{shard_index:05d}.txt").open(
                        "w", encoding="utf-8", newline="\n"
                    )
                    shard_index += 1
                shard.write(line + "\n")
                shard_lines += 1
                kept_lines += 1
                file_kept += 1
                character_count += len(line)
                if len(samples) < 200 and (kept_lines <= 40 or kept_lines % 100_000 == 0):
                    samples.append({
                        "identifier": identifier,
                        "title": item_metadata[identifier]["title"],
                        "text": line[:1000],
                    })
        file_stats.append({
            "identifier": identifier,
            "title": item_metadata[identifier]["title"],
            "license_url": item_metadata[identifier]["license_url"],
            "file": str(text_file),
            "lines": file_lines,
            "kept_lines": file_kept,
            "bytes": text_file.stat().st_size,
        })
    if shard:
        shard.close()

    evidence_text = (
        "# Internet Archive public-licensed Telugu ebooks\n\n"
        "Approved scope: only items whose manifest license URL contains "
        "creativecommons.org/publicdomain/.\n\n"
        "This includes Public Domain Mark 1.0 and CC0 1.0 item records.\n"
        "Original item metadata is preserved in manifest.csv and items.csv.\n"
    )
    EVIDENCE_DIR.joinpath("evidence.md").write_text(evidence_text, encoding="utf-8")

    checksum_output = WORKSPACE / "checks" / "internet-archive-public-licensed.sha256"
    checksum_output.write_text("\n".join(checksum_rows) + "\n", encoding="utf-8")

    sample_output = VERIFICATION_DIR / "samples.jsonl"
    with sample_output.open("w", encoding="utf-8", newline="\n") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")

    sample_rows = "".join(
        f"<li><strong>{html.escape(sample['title'])}</strong>"
        f"<code>{html.escape(sample['text'])}</code></li>"
        for sample in samples
    )
    preview_output = VERIFICATION_DIR / "preview.html"
    preview_output.write_text(
        "<!doctype html><html><head><meta charset=\"utf-8\"><meta name=\"viewport\" "
        "content=\"width=device-width,initial-scale=1\"><title>IA ebook verification</title>"
        "<style>body{font:16px/1.6 system-ui,sans-serif;max-width:1000px;margin:auto;padding:24px}"
        "li{margin-bottom:18px}code{display:block;white-space:pre-wrap;background:#f5f7fb;padding:10px}</style>"
        "</head><body><h1>Internet Archive public-domain Telugu ebook verification</h1>"
        "<p><strong>Scope: CC0 and Public Domain Mark records only.</strong></p>"
        f"<p>{kept_lines:,} lines retained; {duplicate_lines:,} exact duplicates removed.</p>"
        f"<ol>{sample_rows}</ol></body></html>",
        encoding="utf-8",
    )

    manifest = {
        "source_id": "internet-archive-public-licensed",
        "source_name": "Internet Archive public-licensed Telugu ebooks",
        "source_root": str(SOURCE),
        "source_type": "ebook-ocr-corpus",
        "language": "te",
        "rights_status": "approved",
        "commercial_use": True,
        "license_name": "CC0 or Public Domain Mark 1.0",
        "license_url": "https://creativecommons.org/publicdomain/",
        "source_url": "https://archive.org/",
        "revision": "",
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
        "notes": "Only manifest items licensed under Public Domain Mark or CC0 were extracted.",
        "extraction": {
            "format": "internet-archive-djvu-txt",
            "eligible_items": len(eligible_ids),
            "public_domain_items": len(public_domain_ids),
            "text_files": len(text_files),
            "line_count": line_count,
            "kept_lines": kept_lines,
            "duplicate_lines": duplicate_lines,
            "empty_lines": empty_lines,
            "short_lines": short_lines,
            "characters": character_count,
            "normalization": "NFC",
            "deduplicated_exact": True,
            "minimum_line_length": 20,
            "shard_directory": str(SHARDS_DIR),
            "shard_count": shard_index,
            "lines_per_shard": SHARD_LIMIT,
            "verification_preview": str(preview_output),
            "file_stats": file_stats,
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_output = CATALOG_DIR / "internet-archive-public-licensed-v1.json"
    manifest_output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "source": manifest["source_name"],
        "eligible_items": len(eligible_ids),
        "public_domain_items": len(public_domain_ids),
        "text_files": len(text_files),
        "kept": kept_lines,
        "duplicates": duplicate_lines,
        "shards": shard_index,
        "manifest": str(manifest_output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
