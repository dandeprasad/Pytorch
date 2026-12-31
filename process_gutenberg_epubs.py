from __future__ import annotations

import hashlib
import html
import json
import unicodedata
import zipfile
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path


SOURCE = Path(r"E:\Telugu_Ebooks")
WORKSPACE = Path(r"E:\TeluguLLM")
OUTPUT_DIR = WORKSPACE / "02_extracted" / "ebooks" / "project-gutenberg"
SHARDS_DIR = OUTPUT_DIR / "shards"
VERIFICATION_DIR = OUTPUT_DIR / "verification"
EVIDENCE_DIR = WORKSPACE / "rights" / "evidence" / "project-gutenberg"
CATALOG_DIR = WORKSPACE / "manifests" / "catalog"
SHARD_LIMIT = 100_000

BOOKS = {
    "39004.epub": ("https://www.gutenberg.org/ebooks/39004", "శుభలేఖ"),
    "39561.epub": ("https://www.gutenberg.org/ebooks/39561", "అగ్నిగుండం"),
    "40687.epub": ("https://www.gutenberg.org/ebooks/40687", "కొల్లాయి గట్టితే నేమి?"),
    "41845.epub": ("https://www.gutenberg.org/ebooks/41845", "ఓనమాలు"),
    "43220.epub": ("https://www.gutenberg.org/ebooks/43220", "కత్తుల వంతెన"),
    "50178.epub": ("https://www.gutenberg.org/ebooks/50178", "ఈ దారి ఎక్కడికి?"),
}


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
    chunks = []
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
                chunks.append(text)
    return "\n".join(chunks)


def main() -> None:
    for directory in (
        SHARDS_DIR, VERIFICATION_DIR, EVIDENCE_DIR, CATALOG_DIR,
        WORKSPACE / "checks",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    for stale in SHARDS_DIR.glob("shard-*.txt"):
        stale.unlink()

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
    checksums = []

    for filename, (source_url, title) in BOOKS.items():
        epub_path = SOURCE / filename
        if not epub_path.exists():
            continue
        checksums.append({
            "path": str(epub_path),
            "sha256": sha256(epub_path),
            "bytes": epub_path.stat().st_size,
        })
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
            file_lines += 1
            if len(samples) < 200 and (kept_lines <= 40 or kept_lines % 100_000 == 0):
                samples.append({"title": title, "source_url": source_url, "text": line[:1000]})
        file_stats.append({
            "filename": filename,
            "title": title,
            "source_url": source_url,
            "lines": file_lines,
            "kept_lines": file_kept,
            "bytes": epub_path.stat().st_size,
        })
    if shard:
        shard.close()

    evidence = (
        "# Project Gutenberg Telugu ebooks evidence\n\n"
        "The six local items are in Project Gutenberg's Telugu collection.\n"
        "Project Gutenberg states that the vast majority of items are in the US public domain "
        "and permission is included for use of item content.\n\n"
        "- https://www.gutenberg.org/browse/languages/te.html.utf8\n"
        "- https://www.gutenberg.org/policy/permission.html\n"
    )
    EVIDENCE_DIR.joinpath("evidence.md").write_text(evidence, encoding="utf-8")

    checksum_output = WORKSPACE / "checks" / "project-gutenberg-telugu.sha256"
    checksum_output.write_text(
        "".join(f"{item['sha256']}  {item['path']}\n" for item in checksums),
        encoding="utf-8",
    )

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
        "content=\"width=device-width,initial-scale=1\"><title>Project Gutenberg Telugu verification</title>"
        "<style>body{font:16px/1.6 system-ui,sans-serif;max-width:1000px;margin:auto;padding:24px}"
        "li{margin-bottom:18px}code{display:block;white-space:pre-wrap;background:#f5f7fb;padding:10px}</style>"
        "</head><body><h1>Project Gutenberg Telugu verification</h1>"
        "<p><strong>Public-domain scope, subject to US availability and item-level confirmation.</strong></p>"
        f"<p>{kept_lines:,} lines retained; {duplicate_lines:,} exact duplicates removed.</p>"
        f"<ol>{sample_rows}</ol></body></html>",
        encoding="utf-8",
    )

    manifest = {
        "source_id": "project-gutenberg-telugu",
        "source_name": "Project Gutenberg Telugu ebooks",
        "source_root": str(SOURCE),
        "source_type": "epub-corpus",
        "language": "te",
        "rights_status": "approved",
        "commercial_use": True,
        "license_name": "US public domain / Project Gutenberg permission",
        "license_url": "https://www.gutenberg.org/policy/permission.html",
        "source_url": "https://www.gutenberg.org/browse/languages/te.html.utf8",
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
        "notes": "Confirm location-specific redistribution rules outside the US.",
        "extraction": {
            "format": "epub",
            "candidate_files": len(BOOKS),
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
    manifest_output = CATALOG_DIR / "project-gutenberg-telugu-v1.json"
    manifest_output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "source": manifest["source_name"],
        "existing_files": len(file_stats),
        "kept": kept_lines,
        "duplicates": duplicate_lines,
        "shards": shard_index,
        "manifest": str(manifest_output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
