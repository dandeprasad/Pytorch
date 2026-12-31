"""Prepare a provenance-preserving, noncommercial Samanantar review candidate."""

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
INPUT = WORKSPACE / "02_extracted" / "huggingface" / "ai4bharat-samanantar" / "te" / "pair_shards"
OUTPUT = WORKSPACE / "03_clean" / "samanantar-parallel-candidate-v1"
CATALOG = WORKSPACE / "manifests" / "catalog" / "ai4bharat-samanantar-v1.json"
CHECKSUMS = WORKSPACE / "checks" / "ai4bharat-samanantar.sha256"
RAW = WORKSPACE / "01_raw" / "text" / "telugu" / "additional" / "samanantar" / "te"
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
TELUGU = re.compile(r"[\u0c00-\u0c7f]")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_record(record, shard, line_number):
    if not isinstance(record, dict):
        raise ValueError(f"{shard}:{line_number}: expected an object")
    if not isinstance(record.get("source"), str) or not isinstance(record.get("target"), str):
        raise ValueError(f"{shard}:{line_number}: source and target must be strings")
    if record.get("source_language") != "en" or record.get("target_language") != "te":
        raise ValueError(f"{shard}:{line_number}: unexpected languages")
    if record.get("rights_id") != "ai4bharat-samanantar-v1" or type(record.get("index")) is not int:
        raise ValueError(f"{shard}:{line_number}: missing source identity")
    if "extracted_shard" in record or "extracted_line" in record or "quality_flags" in record:
        raise ValueError(f"{shard}:{line_number}: unexpected conflicting field")
    result = dict(record)
    result["source"] = unicodedata.normalize("NFC", record["source"])
    result["target"] = unicodedata.normalize("NFC", record["target"])
    flags = []
    if not result["source"].strip():
        flags.append("empty_source")
    if not result["target"].strip():
        flags.append("empty_target")
    if not TELUGU.search(result["target"]):
        flags.append("target_without_telugu_block")
    if "\ufffd" in result["source"] or "\ufffd" in result["target"]:
        flags.append("replacement_character")
    if CONTROL.search(result["source"]) or CONTROL.search(result["target"]):
        flags.append("control_character")
    result["extracted_shard"] = shard
    result["extracted_line"] = line_number
    result["quality_flags"] = flags
    return result


def verify_raw(checksums, raw_dir):
    entries = checksums.read_text(encoding="utf-8-sig").splitlines()
    if len(entries) != 3:
        raise ValueError("Expected checksums for three raw source shards")
    result = []
    names = set()
    for entry in entries:
        digest, separator, old_path = entry.partition("  ")
        name = Path(old_path).name
        if not separator or not re.fullmatch(r"[a-fA-F0-9]{64}", digest) or name in names:
            raise ValueError("Malformed or duplicate raw checksum entry")
        names.add(name)
        path = raw_dir / name
        actual = sha256_file(path)
        if actual != digest.lower():
            raise ValueError(f"Raw checksum mismatch: {path}")
        result.append({"path": str(path), "sha256": actual, "historical_path": old_path})
    return result


def prepare(input_dir, output_dir, expected_shards, expected_rows, raw_files, catalog_path):
    shards = sorted(input_dir.glob("shard-*.jsonl"))
    if len(shards) != expected_shards or [p.name for p in shards] != [
        f"shard-{i:05d}.jsonl" for i in range(expected_shards)
    ]:
        raise ValueError("Extracted shard set does not match the catalog")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_dir}")
    staging = Path(tempfile.mkdtemp(prefix=output_dir.name + ".building-", dir=output_dir.parent))
    print(f"Writing candidate to {staging}", flush=True)
    counts = Counter()
    files = []
    for shard in shards:
        input_hash = sha256_file(shard)
        output = staging / shard.name
        count = 0
        with shard.open(encoding="utf-8") as source, output.open("x", encoding="utf-8", newline="\n") as dest:
            for line_number, line in enumerate(source, 1):
                record = json.loads(line)
                clean = normalize_record(record, shard.name, line_number)
                counts.update(clean["quality_flags"])
                counts["normalized_source"] += clean["source"] != record["source"]
                counts["normalized_target"] += clean["target"] != record["target"]
                if clean["quality_flags"]:
                    counts["records_with_flags"] += 1
                dest.write(json.dumps(clean, ensure_ascii=False) + "\n")
                count += 1
        if sha256_file(shard) != input_hash:
            raise ValueError(f"Extracted input changed during processing: {shard}")
        files.append({
            "input": str(shard), "input_sha256": input_hash, "records": count,
            "output": output.name, "output_sha256": sha256_file(output),
        })
        counts["records"] += count
        print(f"{shard.name}: {count:,} records", flush=True)
    if counts["records"] != expected_rows:
        raise ValueError(f"Expected {expected_rows} records, got {counts['records']}")
    manifest = {
        "source_id": "ai4bharat-samanantar",
        "status": "candidate-pending-quality-and-rights-review",
        "training_ready": False,
        "commercial_use": False,
        "license": "CC-BY-NC-4.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "catalog": str(catalog_path),
        "catalog_sha256": sha256_file(catalog_path),
        "preparation_script": str(Path(__file__).resolve()),
        "preparation_script_sha256": sha256_file(Path(__file__)),
        "raw_files_verified_against_historical_checksums": raw_files,
        "counts": dict(counts),
        "shards": files,
        "processing": [
            "Normalize source and target to NFC and preserve all pairs and input fields.",
            "Record extracted shard and one-based line number for each pair.",
            "Flag empty text, missing Telugu-block characters, replacement and control characters.",
        ],
        "limitations": [
            "Flags are not language, privacy, alignment, or translation-quality validation.",
            "No deduplication, source-group split or benchmark leakage check was performed.",
            "Original-source completeness and record-to-raw mapping require independent validation.",
            "Source and derivative rights, attribution and noncommercial restrictions remain subject to review.",
            "Do not use for training until quality, rights, privacy and split reviews are complete.",
        ],
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staging.rename(output_dir)
    return manifest


def main():
    if len(sys.argv) != 1:
        raise SystemExit("Usage: python prepare_samanantar_candidate.py")
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    if (catalog["source_id"] != "ai4bharat-samanantar" or catalog["license_name"] != "CC-BY-NC-4.0"
            or catalog["rights_status"] != "approved" or catalog["commercial_use"] is not False):
        raise ValueError("Unexpected catalog source, rights status, or noncommercial license")
    raw_files = verify_raw(CHECKSUMS, RAW)
    result = prepare(INPUT, OUTPUT, catalog["extraction"]["pair_shards"],
                     catalog["extraction"]["row_count"], raw_files, CATALOG)
    print(json.dumps(result["counts"]), flush=True)


if __name__ == "__main__":
    main()
