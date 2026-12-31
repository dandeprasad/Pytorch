"""Screen extracted IndicCorpV2 shards into a traceable review candidate."""

import hashlib
import json
import re
import sys
import tempfile
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


WORKSPACE = Path(r"E:\TeluguLLM")
INPUT = WORKSPACE / "02_extracted" / "huggingface" / "ai4bharat-indiccorpv2" / "te" / "shards"
OUTPUT = WORKSPACE / "03_clean" / "indiccorpv2-candidate-v1"
CATALOG = WORKSPACE / "manifests" / "catalog" / "ai4bharat-indiccorpv2-v1.json"
CHECKSUM = WORKSPACE / "checks" / "ai4bharat-indiccorpv2.sha256"
RAW = WORKSPACE / "01_raw" / "text" / "telugu" / "additional" / "IndicCorpV2" / "data" / "te.txt"
TELUGU = re.compile(r"[\u0c00-\u0c7f]")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def quality_flags(line):
    flags = []
    try:
        text = line.decode("utf-8")
    except UnicodeDecodeError:
        return ["invalid_utf8"]
    if not text.strip():
        flags.append("empty")
    if not TELUGU.search(text):
        flags.append("without_telugu_block")
    if "\ufffd" in text:
        flags.append("replacement_character")
    if CONTROL.search(text):
        flags.append("control_character")
    if not unicodedata.is_normalized("NFC", text):
        flags.append("not_nfc")
    return flags


def verify_raw(raw_path, checksum_path):
    entries = checksum_path.read_text(encoding="utf-8-sig").splitlines()
    if len(entries) != 1:
        raise ValueError("Expected exactly one IndicCorpV2 raw checksum")
    expected, separator, historical = entries[0].partition("  ")
    if not separator or not re.fullmatch(r"[a-fA-F0-9]{64}", expected):
        raise ValueError("Malformed IndicCorpV2 checksum")
    actual = sha256_file(raw_path)
    if actual != expected.lower():
        raise ValueError(f"Raw checksum mismatch: {raw_path}")
    return {"path": str(raw_path), "sha256": actual, "historical_path": historical}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    temporary.replace(path)


def prepare(input_dir, output_dir, expected_shards, expected_rows, raw_info, catalog_path):
    shards = sorted(input_dir.glob("shard-*.txt"))
    if len(shards) != expected_shards or [p.name for p in shards] != [
        f"shard-{index:05d}.txt" for index in range(expected_shards)
    ]:
        raise ValueError("Extracted shard set does not match the catalog")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_dir}")
    staging = Path(tempfile.mkdtemp(prefix=output_dir.name + ".building-", dir=output_dir.parent))
    print(f"Writing candidate to {staging}", flush=True)
    counts = Counter()
    files = []
    progress = {"status": "in_progress", "completed_shards": files}
    write_json(staging / "progress.json", progress)
    for source in shards:
        target = staging / source.name
        review = staging / (source.stem + ".review.jsonl")
        input_digest = hashlib.sha256()
        output_digest = hashlib.sha256()
        shard_counts = Counter()
        with source.open("rb") as input_stream, target.open("xb") as output_stream, \
                review.open("x", encoding="utf-8", newline="\n") as review_stream:
            for line_number, line in enumerate(input_stream, 1):
                input_digest.update(line)
                flags = quality_flags(line)
                shard_counts["input_rows"] += 1
                if flags:
                    shard_counts["review_rows"] += 1
                    shard_counts.update(flags)
                    review_stream.write(json.dumps({"source_line": line_number, "flags": flags}) + "\n")
                else:
                    output_stream.write(line)
                    output_digest.update(line)
                    shard_counts["kept_rows"] += 1
        if shard_counts["input_rows"] != shard_counts["kept_rows"] + shard_counts["review_rows"]:
            raise RuntimeError(f"Row counts do not reconcile: {source}")
        source_hash = input_digest.hexdigest()
        output_hash = output_digest.hexdigest()
        if sha256_file(source) != source_hash or sha256_file(target) != output_hash:
            raise RuntimeError(f"Source changed or output failed verification: {source}")
        entry = {
            "input": str(source), "input_sha256": source_hash,
            "output": target.name, "output_sha256": output_hash,
            "review": review.name, "review_sha256": sha256_file(review),
            "counts": dict(shard_counts),
        }
        counts.update(shard_counts)
        files.append(entry)
        write_json(staging / "progress.json", progress)
        print(f"{source.name}: {shard_counts['input_rows']:,} rows; {shard_counts['review_rows']:,} for review", flush=True)
    if counts["input_rows"] != expected_rows:
        raise ValueError(f"Expected {expected_rows} extracted rows; found {counts['input_rows']}")
    manifest = {
        "source_id": "ai4bharat-indiccorpv2",
        "status": "candidate-pending-quality-and-rights-review",
        "training_ready": False,
        "split": None,
        "license": "CC0-1.0 dataset claim; underlying source restrictions require review",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "catalog": str(catalog_path),
        "catalog_sha256": sha256_file(catalog_path),
        "preparation_script": str(Path(__file__).resolve()),
        "preparation_script_sha256": sha256_file(Path(__file__)),
        "raw_source_verified_against_historical_checksum": raw_info,
        "counts": dict(counts),
        "shards": files,
        "processing": [
            "Preserve unflagged extracted lines byte-for-byte; retain source shard and ordering.",
            "Separate invalid UTF-8, empty, missing Telugu-block, replacement-character, control-character and non-NFC lines for review.",
            "Review sidecars record one-based extracted source line and flags; flagged text remains in the extracted input.",
            "Output line provenance is recoverable from the ordered review sidecar and input shard.",
        ],
        "limitations": [
            "Extracted source line provenance does not identify the original raw document or website.",
            "Automated checks do not establish language quality, privacy, rights or source independence.",
            "The earlier extraction already removed duplicates and short lines and decoded errors with replacement.",
            "No new deduplication, source-group split or benchmark leakage check was performed.",
            "Do not use for training until quality, rights, privacy and split reviews are complete.",
        ],
    }
    write_json(staging / "manifest.json", manifest)
    progress["status"] = "complete"
    write_json(staging / "progress.json", progress)
    staging.rename(output_dir)
    return manifest


def main():
    if len(sys.argv) != 1:
        raise SystemExit("Usage: python prepare_indiccorpv2_candidate.py")
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    if (catalog["source_id"] != "ai4bharat-indiccorpv2" or catalog["license_name"] != "CC0-1.0"
            or catalog["rights_status"] != "approved"):
        raise ValueError("Unexpected IndicCorpV2 catalog source, license, or rights status")
    print("Verifying the raw corpus checksum...", flush=True)
    raw_info = verify_raw(RAW, CHECKSUM)
    prepare(INPUT, OUTPUT, catalog["extraction"]["output_shards"],
            catalog["extraction"]["kept_lines"], raw_info, CATALOG)


if __name__ == "__main__":
    main()
