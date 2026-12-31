from __future__ import annotations

import hashlib
import json
import unicodedata
import html
from datetime import datetime, timezone
from pathlib import Path


SOURCE = Path(r"E:\huggingface_datasets\telugu\additional\IndicCorpV2\data\te.txt")
WORKSPACE = Path(r"E:\TeluguLLM")
OUTPUT_DIR = WORKSPACE / "02_extracted" / "huggingface" / "ai4bharat-indiccorpv2" / "te"
SHARD_DIR = OUTPUT_DIR / "shards"
VERIFICATION_DIR = OUTPUT_DIR / "verification"
EVIDENCE_DIR = WORKSPACE / "rights" / "evidence" / "ai4bharat-indiccorpv2"
CATALOG_DIR = WORKSPACE / "manifests" / "catalog"
OUTPUT = OUTPUT_DIR / "telugu.txt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    for directory in (OUTPUT_DIR, EVIDENCE_DIR, CATALOG_DIR, WORKSPACE / "checks"):
        directory.mkdir(parents=True, exist_ok=True)
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    VERIFICATION_DIR.mkdir(parents=True, exist_ok=True)

    if OUTPUT.exists():
        OUTPUT.unlink()
    for stale_shard in SHARD_DIR.glob("shard-*.txt"):
        stale_shard.unlink()

    seen_hashes: set[bytes] = set()

    input_bytes = SOURCE.stat().st_size
    source_sha = sha256(SOURCE)
    line_count = 0
    kept_lines = 0
    duplicate_lines = 0
    empty_lines = 0
    short_lines = 0
    telugu_characters = 0
    english_characters = 0
    characters = 0
    shard_index = 0
    shard_limit = 100_000
    shard_lines = 0
    target = None
    sample_lines = []

    try:
        with SOURCE.open("r", encoding="utf-8", errors="replace") as source:
            for raw_line in source:
                line_count += 1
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

                if shard_lines == 0:
                    if target:
                        target.close()
                    shard_path = SHARD_DIR / f"shard-{shard_index:05d}.txt"
                    target = shard_path.open("w", encoding="utf-8", newline="\n")
                    shard_index += 1

                target.write(line + "\n")
                shard_lines += 1
                kept_lines += 1
                characters += len(line)

                if len(sample_lines) < 200 and (kept_lines <= 40 or kept_lines % 100_000 == 0):
                    sample_lines.append(line)

                for char in line:
                    codepoint = ord(char)
                    if 0x0C00 <= codepoint <= 0x0C7F:
                        telugu_characters += 1
                    elif char.isascii() and char.isalpha():
                        english_characters += 1

                if shard_lines >= shard_limit:
                    target.close()
                    target = None
                    shard_lines = 0

    finally:
        if target:
            target.close()

    evidence_text = (
        "# ai4bharat/IndicCorpV2 evidence\n\n"
        "License: CC0 1.0 Universal (Creative Commons Public Domain Dedication).\n\n"
        "Recorded evidence:\n\n"
        "- https://huggingface.co/datasets/ai4bharat/IndicCorpV2\n"
        "- https://huggingface.co/datasets/ai4bharat/IndicCorpV2/raw/main/README.md\n"
        "- https://creativecommons.org/publicdomain/zero/1.0/\n\n"
        "Commercial and noncommercial use: no separate rights restriction is recorded.\n"
    )
    (EVIDENCE_DIR / "evidence.md").write_text(evidence_text, encoding="utf-8")

    sample_output = VERIFICATION_DIR / "samples.txt"
    sample_output.write_text("\n".join(sample_lines), encoding="utf-8")

    sample_rows = "".join(
        f"<li><code>{html.escape(line[:500])}</code></li>"
        for line in sample_lines
    )
    preview_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>IndicCorpV2 Telugu verification</title>
  <style>
    body{{font:16px/1.6 system-ui,sans-serif;max-width:1000px;margin:auto;padding:24px;color:#172033}}
    code{{display:block;white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7fb;padding:10px;border-radius:8px}}
    li{{margin-bottom:12px}}
  </style>
</head>
<body>
  <h1>IndicCorpV2 Telugu verification samples</h1>
  <p>License: CC0-1.0. Lines: {kept_lines:,} retained, {duplicate_lines:,} exact duplicates removed, {empty_lines:,} empty, {short_lines:,} shorter than 20 characters.</p>
  <ol>{sample_rows}</ol>
</body>
</html>
"""
    (VERIFICATION_DIR / "preview.html").write_text(preview_html, encoding="utf-8")

    with (WORKSPACE / "checks" / "ai4bharat-indiccorpv2.sha256").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        handle.write(f"{source_sha}  {SOURCE}\n")

    manifest = {
        "source_id": "ai4bharat-indiccorpv2",
        "source_name": "ai4bharat/IndicCorpV2",
        "source_root": str(SOURCE),
        "source_type": "monolingual-corpus",
        "language": "te",
        "rights_status": "approved",
        "commercial_use": True,
        "license_name": "CC0-1.0",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "source_url": "https://huggingface.co/datasets/ai4bharat/IndicCorpV2",
        "revision": "2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f",
        "downloaded_at": "2026-12-23",
        "checksum": str(WORKSPACE / "checks" / "ai4bharat-indiccorpv2.sha256"),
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
        "processing_status": "cleaning",
        "notes": "Monolingual Telugu text for tokenizer and pretraining. Review upstream-source restrictions before derivative training.",
        "extraction": {
            "format": "text-lines",
            "input_bytes": input_bytes,
            "output_directory": str(SHARD_DIR),
            "output_shards": shard_index,
            "lines_per_shard": shard_limit,
            "verification_samples": str(sample_output),
            "verification_preview": str(VERIFICATION_DIR / "preview.html"),
            "line_count": line_count,
            "kept_lines": kept_lines,
            "duplicate_lines": duplicate_lines,
            "empty_lines": empty_lines,
            "short_lines": short_lines,
            "characters": characters,
            "telugu_characters": telugu_characters,
            "english_characters": english_characters,
            "normalization": "NFC",
            "deduplicated_exact": True,
            "minimum_line_length": 20,
            "split": None,
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    manifest_output = CATALOG_DIR / "ai4bharat-indiccorpv2-v1.json"
    with manifest_output.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    stats_output = WORKSPACE / "checks" / "indiccorpv2-extraction-stats.json"
    with stats_output.open("w", encoding="utf-8") as handle:
        json.dump({
            "source_sha256": source_sha,
            **manifest["extraction"],
        }, handle, ensure_ascii=False, indent=2)

    print(json.dumps({
        "source": manifest["source_name"],
        "license": manifest["license_name"],
        "line_count": line_count,
        "kept_lines": kept_lines,
        "duplicate_lines": duplicate_lines,
        "manifest": str(manifest_output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
