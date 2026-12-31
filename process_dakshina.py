from __future__ import annotations

import gzip
import hashlib
import html
import json
import unicodedata
from datetime import datetime, timezone
from pathlib import Path


SOURCE = Path(r"E:\huggingface_datasets\telugu\additional\dakshina")
WORKSPACE = Path(r"E:\TeluguLLM")
OUTPUT_DIR = WORKSPACE / "02_extracted" / "huggingface" / "google-dakshina"
NATIVE_DIR = OUTPUT_DIR / "native_text" / "shards"
ROMAN_DIR = OUTPUT_DIR / "romanized_text" / "shards"
VERIFICATION_DIR = OUTPUT_DIR / "verification"
EVIDENCE_DIR = WORKSPACE / "rights" / "evidence" / "google-dakshina"
CATALOG_DIR = WORKSPACE / "manifests" / "catalog"
SHARD_LIMIT = 100_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def process_lines(files: list[Path], output_dir: Path, label: str) -> dict:
    for stale in output_dir.glob("shard-*.txt"):
        stale.unlink()
    seen_hashes: set[bytes] = set()
    line_count = 0
    kept_lines = 0
    duplicate_lines = 0
    empty_lines = 0
    short_lines = 0
    characters = 0
    shard_index = 0
    shard_lines = 0
    shard = None
    samples = []
    checksums = []

    for source_file in files:
        checksums.append({
            "path": str(source_file),
            "sha256": sha256(source_file),
            "bytes": source_file.stat().st_size,
        })
        opener = gzip.open if source_file.suffix.lower() == ".gz" else open
        with opener(source_file, "rt", encoding="utf-8", errors="replace") as handle:
            for raw_line in handle:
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

                if shard_lines >= SHARD_LIMIT:
                    if shard:
                        shard.close()
                    shard = None
                    shard_lines = 0
                if shard is None:
                    shard = (output_dir / f"shard-{shard_index:05d}.txt").open(
                        "w", encoding="utf-8", newline="\n"
                    )
                    shard_index += 1
                shard.write(line + "\n")
                shard_lines += 1
                kept_lines += 1
                characters += len(line)
                if len(samples) < 200 and (kept_lines <= 40 or kept_lines % 100_000 == 0):
                    samples.append({"file": source_file.name, "text": line[:1000]})
    if shard:
        shard.close()

    sample_output = VERIFICATION_DIR / f"{label}-samples.jsonl"
    with sample_output.open("w", encoding="utf-8", newline="\n") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")

    return {
        "input_files": len(files),
        "input_files_detail": [str(path) for path in files],
        "line_count": line_count,
        "kept_lines": kept_lines,
        "duplicate_lines": duplicate_lines,
        "empty_lines": empty_lines,
        "short_lines": short_lines,
        "characters": characters,
        "shard_directory": str(output_dir),
        "shard_count": shard_index,
        "lines_per_shard": SHARD_LIMIT,
        "verification_samples": str(sample_output),
        "checksums": checksums,
    }


def main() -> None:
    for directory in (
        NATIVE_DIR, ROMAN_DIR, VERIFICATION_DIR, EVIDENCE_DIR,
        CATALOG_DIR, WORKSPACE / "checks",
    ):
        directory.mkdir(parents=True, exist_ok=True)

    native_files = sorted((SOURCE / "native_script_wikipedia").glob("*.native.txt")) + sorted(
        (SOURCE / "native_script_wikipedia").glob("*.txt.gz")
    )
    native_files = [path for path in native_files if "train" in path.name or "full.text" in path.name]
    native_files += sorted((SOURCE / "romanized").glob("*.native.txt"))
    native_files = list(dict.fromkeys(native_files))

    roman_files = sorted((SOURCE / "romanized").glob("*.roman.txt"))
    roman_files += sorted((SOURCE / "lexicons").glob("*.tsv"))

    native_stats = process_lines(native_files, NATIVE_DIR, "native")
    roman_stats = process_lines(roman_files, ROMAN_DIR, "romanized")

    evidence = (
        "# google-research-datasets/dakshina evidence\n\n"
        "License: CC-BY-SA-4.0 Attribution-ShareAlike 4.0 International.\n\n"
        "- https://github.com/google-research-datasets/dakshina\n"
        "- https://creativecommons.org/licenses/by-sa/4.0/\n\n"
        "Commercial use is allowed with attribution and ShareAlike terms for compatible derivatives.\n"
    )
    EVIDENCE_DIR.joinpath("evidence.md").write_text(evidence, encoding="utf-8")

    all_checksums = native_stats["checksums"] + roman_stats["checksums"]
    unique_checksums = {(item["path"], item["sha256"]) for item in all_checksums}
    checksum_output = WORKSPACE / "checks" / "google-dakshina.sha256"
    checksum_output.write_text(
        "".join(f"{sha}  {path}\n" for path, sha in sorted(unique_checksums)),
        encoding="utf-8",
    )

    native_preview = []
    roman_preview = []
    if Path(native_stats["verification_samples"]).exists():
        native_preview = [
            json.loads(line)
            for line in Path(native_stats["verification_samples"]).read_text(
                encoding="utf-8"
            ).splitlines()
        ]
    if Path(roman_stats["verification_samples"]).exists():
        roman_preview = [
            json.loads(line)
            for line in Path(roman_stats["verification_samples"]).read_text(
                encoding="utf-8"
            ).splitlines()
        ]

    def list_items(samples: list[dict]) -> str:
        return "".join(
            f"<li><strong>{html.escape(sample['file'])}</strong>"
            f"<code>{html.escape(sample['text'])}</code></li>"
            for sample in samples
        )

    preview_output = VERIFICATION_DIR / "preview.html"
    preview_output.write_text(
        "<!doctype html><html><head><meta charset=\"utf-8\"><meta name=\"viewport\" "
        "content=\"width=device-width,initial-scale=1\"><title>Dakshina Telugu verification</title>"
        "<style>body{font:16px/1.6 system-ui,sans-serif;max-width:1000px;margin:auto;padding:24px}"
        "li{margin-bottom:18px}code{display:block;white-space:pre-wrap;background:#f5f7fb;padding:10px}</style>"
        "</head><body><h1>Dakshina Telugu verification</h1>"
        "<p><strong>License: CC-BY-SA-4.0.</strong></p>"
        "<h2>Native-script samples</h2>"
        f"<ol>{list_items(native_preview)}</ol><h2>Romanized samples</h2>"
        f"<ol>{list_items(roman_preview)}</ol></body></html>",
        encoding="utf-8",
    )

    manifest = {
        "source_id": "google-dakshina",
        "source_name": "Google Dakshina Telugu",
        "source_root": str(SOURCE),
        "source_type": "native-wikipedia-and-romanization",
        "language": "te",
        "rights_status": "approved",
        "commercial_use": True,
        "license_name": "CC-BY-SA-4.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "source_url": "https://github.com/google-research-datasets/dakshina",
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
        "notes": "CC-BY-SA requires attribution and ShareAlike-compatible handling of derivative datasets.",
        "extraction": {
            "format": "tsv/txt/gzip",
            "native": native_stats,
            "romanized": roman_stats,
            "verification_preview": str(preview_output),
            "normalization": "NFC",
            "deduplicated_exact": True,
            "minimum_line_length": 20,
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    for stats in (native_stats, roman_stats):
        stats.pop("checksums", None)

    manifest_output = CATALOG_DIR / "google-dakshina-v1.json"
    manifest_output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "source": manifest["source_name"],
        "native_kept": native_stats["kept_lines"],
        "romanized_kept": roman_stats["kept_lines"],
        "manifest": str(manifest_output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
