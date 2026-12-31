from __future__ import annotations

import hashlib
import html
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
    return digest.iter_digest() if False else digest.hexdigest()


def main() -> None:
    if len(sys.argv) < 4:
        raise SystemExit("Usage: process_transcript_folder.py <source-id> <source-name> <source-folder>")

    source_id = sys.argv[1]
    source_name = sys.argv[2]
    source_folder = Path(sys.argv[3])
    workspace = Path(r"E:\TeluguLLM")
    output_dir = workspace / "02_extracted" / "transcripts" / source_id
    shards_dir = output_dir / "shards"
    verification_dir = output_dir / "verification"
    evidence_dir = workspace / "rights" / "evidence" / source_id
    catalog_dir = workspace / "manifests" / "catalog"
    for directory in (shards_dir, verification_dir, evidence_dir, catalog_dir, workspace / "checks"):
        directory.mkdir(parents=True, exist_ok=True)
    for stale in shards_dir.glob("shard-*.txt"):
        stale.unlink()

    text_files = sorted(
        path for path in source_folder.rglob("*")
        if path.is_file() and path.suffix.lower() in {".txt", ".srt"}
    )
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

    for text_file in text_files:
        file_lines = 0
        file_kept = 0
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
                    shard = (shards_dir / f"shard-{shard_index:05d}.txt").open(
                        "w", encoding="utf-8", newline="\n"
                    )
                    shard_index += 1
                shard.write(line + "\n")
                shard_lines += 1
                kept_lines += 1
                file_kept += 1
                character_count += len(line)
                if len(samples) < 200 and (kept_lines <= 40 or kept_lines % 100_000 == 0):
                    samples.append({"file": text_file.name, "text": line[:1000]})
        checksum_rows.append(f"{sha256(text_file)}  {text_file}")
        file_stats.append({
            "file": str(text_file),
            "lines": file_lines,
            "kept_lines": file_kept,
            "bytes": text_file.stat().st_size,
        })
    if shard:
        shard.close()

    checksum_output = workspace / "checks" / f"{source_id}.sha256"
    checksum_output.write_text("\n".join(checksum_rows) + "\n", encoding="utf-8")

    evidence_dir.joinpath("evidence.md").write_text(
        f"# {source_name} evidence\n\n"
        "Rights status: blocked pending verification.\n\n"
        "Verify channel ownership, applicable licenses, reuse rights, and transcript extraction rights "
        "before any model training use.\n",
        encoding="utf-8",
    )

    sample_output = verification_dir / "samples.jsonl"
    with sample_output.open("w", encoding="utf-8", newline="\n") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")

    sample_rows = "".join(
        f"<li><strong>{html.escape(sample['file'])}</strong><code>{html.escape(sample['text'])}</code></li>"
        for sample in samples
    )
    preview_output = verification_dir / "preview.html"
    preview_output.write_text(
        "<!doctype html><html><head><meta charset=\"utf-8\"><meta name=\"viewport\" "
        "content=\"width=device-width,initial-scale=1\"><title>Transcript verification</title>"
        "<style>body{font:16px/1.6 system-ui,sans-serif;max-width:1000px;margin:auto;padding:24px}"
        "li{margin-bottom:18px}code{display:block;white-space:pre-wrap;background:#f5f7fb;padding:10px}</style>"
        "</head><body>"
        f"<h1>{html.escape(source_name)} verification samples</h1>"
        "<p><strong>Rights: blocked pending verification.</strong></p>"
        f"<p>{kept_lines:,} lines retained; {duplicate_lines:,} duplicates removed.</p>"
        f"<ol>{sample_rows}</ol></body></html>",
        encoding="utf-8",
    )

    manifest = {
        "source_id": source_id,
        "source_name": source_name,
        "source_root": str(source_folder),
        "source_type": "transcripts",
        "language": "te",
        "rights_status": "blocked",
        "commercial_use": False,
        "license_name": "",
        "license_url": "",
        "source_url": "",
        "revision": "",
        "downloaded_at": "2026-12-23",
        "checksum": str(checksum_output),
        "allowed_activities": [],
        "allowed_commercial_activities": [],
        "processing_status": "ready",
        "notes": "Blocked until channel/source reuse rights are verified.",
        "extraction": {
            "format": "txt/srt",
            "files": len(text_files),
            "line_count": line_count,
            "kept_lines": kept_lines,
            "duplicate_lines": duplicate_lines,
            "empty_lines": empty_lines,
            "short_lines": short_lines,
            "characters": character_count,
            "normalization": "NFC",
            "deduplicated_exact": True,
            "minimum_line_length": 20,
            "shard_directory": str(shards_dir),
            "shard_count": shard_index,
            "lines_per_shard": SHARD_LIMIT,
            "verification_preview": str(preview_output),
            "file_stats": file_stats,
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_output = catalog_dir / f"{source_id}-v1.json"
    manifest_output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "source": source_name,
        "files": len(text_files),
        "kept": kept_lines,
        "duplicates": duplicate_lines,
        "shards": shard_index,
        "manifest": str(manifest_output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
