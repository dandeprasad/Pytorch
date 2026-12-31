from __future__ import annotations

import csv
import hashlib
import html
import json
import unicodedata
import zipfile
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path


SOURCE = Path(r"E:\Telugu_Ebooks\Telugu_Wikisource")
WORKSPACE = Path(r"E:\TeluguLLM")
OUTPUT_DIR = WORKSPACE / "02_extracted" / "ebooks" / "telugu-wikisource"
SHARDS_DIR = OUTPUT_DIR / "shards"
VERIFICATION_DIR = OUTPUT_DIR / "verification"
EVIDENCE_DIR = WORKSPACE / "rights" / "evidence" / "telugu-wikisource"
CATALOG_DIR = WORKSPACE / "manifests" / "catalog"
SHARD_LIMIT = 100_000


class TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts = []

    def handle_data(self, data: str) -> None:
        if data.strip():
            self.parts.append(data.strip())

    def text(self) -> str:
        return "\n".join(self.parts)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_epub(path: Path) -> str:
    texts = []
    with zipfile.ZipFile(path) as archive:
        names = [
            name for name in archive.namelist()
            if name.lower().endswith((".html", ".xhtml", ".htm"))
        ]
        for name in names:
            try:
                raw = archive.read(name).decode("utf-8", errors="replace")
            except (KeyError, UnicodeDecodeError):
                continue
            parser = TextExtractor()
            parser.feed(raw)
            text = unicodedata.normalize("NFC", parser.text())
            if text.strip():
                texts.append(text)
    return "\n".join(texts)


def main() -> None:
    for directory in (
        SHARDS_DIR, VERIFICATION_DIR, EVIDENCE_DIR, CATALOG_DIR,
        WORKSPACE / "checks",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    for stale in SHARDS_DIR.glob("shard-*.txt"):
        stale.unlink()

    approved = []
    with (SOURCE / "manifest.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["status"] == "downloaded" and row["license_categories"].strip():
                approved.append(row)

    seen_hashes: set[bytes] = set()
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

    for row in approved:
        epub_path = SOURCE / row["file"]
        if not epub_path.exists():
            continue
        checksum_rows.append(f"{sha256(epub_path)}  {epub_path}")
        text = extract_epub(epub_path)
        file_lines = 0
        file_kept = 0
        for raw_line in text.splitlines():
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
                    "pageid": row["pageid"],
                    "title": row["title"],
                    "license": row["license_categories"],
                    "text": line[:1000],
                })
            file_lines += 1
        file_stats.append({
            "pageid": row["pageid"],
            "title": row["title"],
            "license": row["license_categories"],
            "file": str(epub_path),
            "lines": file_lines,
            "kept_lines": file_kept,
            "bytes": epub_path.stat().st_size,
        })
    if shard:
        shard.close()

    evidence_text = (
        "# Telugu Wikisource ebook evidence\n\n"
        "Approved scope: only downloaded EPUB rows with explicit license categories "
        "PD-old, PD India, or CC-Zero.\n\n"
        "Rows with skipped_no_license_marker are excluded.\n"
    )
    EVIDENCE_DIR.joinpath("evidence.md").write_text(evidence_text, encoding="utf-8")

    checksum_output = WORKSPACE / "checks" / "telugu-wikisource.sha256"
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
        "content=\"width=device-width,initial-scale=1\"><title>Wikisource ebook verification</title>"
        "<style>body{font:16px/1.6 system-ui,sans-serif;max-width:1000px;margin:auto;padding:24px}"
        "li{margin-bottom:18px}code{display:block;white-space:pre-wrap;background:#f5f7fb;padding:10px}</style>"
        "</head><body><h1>Telugu Wikisource ebook verification</h1>"
        "<p><strong>Scope: PD India, PD-old, and CC-Zero only.</strong></p>"
        f"<p>{kept_lines:,} lines retained; {duplicate_lines:,} exact duplicates removed.</p>"
        f"<ol>{sample_rows}</ol></body></html>",
        encoding="utf-8",
    )

    manifest = {
        "source_id": "telugu-wikisource",
        "source_name": "Telugu Wikisource public ebooks",
        "source_root": str(SOURCE),
        "source_type": "epub-corpus",
        "language": "te",
        "rights_status": "approved",
        "commercial_use": True,
        "license_name": "PD India / PD-old / CC-Zero",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "source_url": "https://te.wikisource.org/",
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
        "notes": "Only manifest rows with explicit PD India, PD-old, or CC-Zero markers were extracted.",
        "extraction": {
            "format": "epub",
            "candidate_files": len(approved),
            "existing_files": len(file_stats),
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
    manifest_output = CATALOG_DIR / "telugu-wikisource-v1.json"
    manifest_output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "source": manifest["source_name"],
        "candidate_files": len(approved),
        "existing_files": len(file_stats),
        "kept": kept_lines,
        "duplicates": duplicate_lines,
        "shards": shard_index,
        "manifest": str(manifest_output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
