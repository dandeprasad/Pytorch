"""Audit structured source rows without copying content or approving training."""

import csv
import hashlib
import json
import random
import tempfile
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from prepare_indiccorpv2_candidate import quality_flags, sha256_file, write_json


WORKSPACE = Path(r"E:\TeluguLLM")
HISTORICAL_ROOT = Path(r"E:\huggingface_datasets\telugu")
RAW_ROOT = WORKSPACE / "01_raw" / "text" / "telugu"
CATALOG = WORKSPACE / "manifests" / "catalog"
OUTPUT = WORKSPACE / "manifests" / "structured-csv-quality-audit-2026-12-31"
SOURCES = {
    "akash-telugu-songs": (["Telugu Lyrics"], True),
    "desik-telugu-riddles": (["inputs", "targets"], True),
    "surya-telugu-news": (["inputs", "targets"], True),
    "surya-telugu-poems": (["inputs", "targets"], True),
    "jayasuryajsk-telugu-eng": (["input", "output", "instruction"], False),
}
SEED = "2026-12-31-structured-csv-v1"


def sample_add(sample, size, seen, value, rng):
    if len(sample) < size:
        sample.append(value)
    else:
        index = rng.randrange(seen)
        if index < size:
            sample[index] = value


def audit_source(path, expected_hash, expected_rows, columns, required, telugu, findings, source_id):
    if sha256_file(path) != expected_hash:
        raise ValueError(f"Source checksum mismatch: {path}")
    rng = random.Random(f"{SEED}:{source_id}:all")
    flagged_rng = random.Random(f"{SEED}:{source_id}:flagged")
    sample = []
    flagged_sample = []
    counts = Counter()
    seen = {}
    csv.field_size_limit(16 * 1024 * 1024)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"Missing or duplicate CSV headers: {path}")
        if not set(columns).issubset(reader.fieldnames) or not set(required).issubset(columns):
            raise ValueError(f"Missing required CSV columns: {path}")
        for number, row in enumerate(reader, 1):
            if None in row:
                raise ValueError(f"Extra CSV fields: {path}, data row {number}")
            missing = [column for column in required if not (row[column] or "").strip()]
            values = [unicodedata.normalize("NFC", (row[column] or "").strip()) for column in columns]
            flags = quality_flags("\n".join(row[column] or "" for column in columns).encode("utf-8"))
            if not telugu:
                flags = [flag for flag in flags if flag != "without_telugu_block"]
            if missing:
                flags.append("missing_required_field")
            digest = hashlib.sha256(json.dumps(values, ensure_ascii=False).encode("utf-8")).hexdigest()
            duplicate_of = seen.get(digest)
            if duplicate_of is None:
                seen[digest] = number
            else:
                flags.append("possible_exact_duplicate")
            counts["records"] += 1
            sample_add(sample, 100, number, number, rng)
            if flags:
                reference = {"source_id": source_id, "data_row": number, "flags": flags}
                if missing:
                    reference["missing_fields"] = missing
                if duplicate_of is not None:
                    reference["possible_duplicate_of_data_row"] = duplicate_of
                findings.write(json.dumps(reference, ensure_ascii=False) + "\n")
                counts["records_with_findings"] += 1
                counts.update(flags)
                sample_add(flagged_sample, 20, counts["records_with_findings"], number, flagged_rng)
    if counts["records"] != expected_rows or sha256_file(path) != expected_hash:
        raise ValueError(f"Source count mismatch or source changed: {path}")
    return {
        "input": str(path),
        "input_sha256": expected_hash,
        "columns_checked": columns,
        "required_fields": required,
        "counts": dict(counts),
        "all_record_sample_data_rows": sorted(sample),
        "flagged_sample_data_rows": sorted(flagged_sample),
    }


def audit(workspace=WORKSPACE, output=OUTPUT):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    print(f"Writing audit to {stage}", flush=True)
    results = {}
    with (stage / "findings.jsonl").open("x", encoding="utf-8", newline="\n") as findings:
        for source_id, (required, telugu) in SOURCES.items():
            catalog_path = workspace / "manifests" / "catalog" / f"{source_id}-v1.json"
            catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
            if catalog["source_id"] != source_id:
                raise ValueError(f"Unexpected catalog identity: {catalog_path}")
            historical = Path(catalog["source_root"])
            source = workspace / "01_raw" / "text" / "telugu" / historical.relative_to(HISTORICAL_ROOT)
            checksum_path = workspace / "checks" / f"{source_id}.sha256"
            lines = checksum_path.read_text(encoding="utf-8-sig").splitlines()
            if len(lines) != 1:
                raise ValueError(f"Expected one checksum entry: {checksum_path}")
            expected_hash, separator, recorded_path = lines[0].partition("  ")
            if not separator or len(expected_hash) != 64 or Path(recorded_path) != historical:
                raise ValueError(f"Unexpected checksum entry: {checksum_path}")
            results[source_id] = audit_source(
                source, expected_hash.lower(), catalog["extraction"]["input_rows"],
                catalog["extraction"]["text_columns"], required, telugu, findings, source_id,
            )
            results[source_id]["catalog"] = str(catalog_path)
            results[source_id]["catalog_sha256"] = sha256_file(catalog_path)
            results[source_id]["rights_status"] = catalog["rights_status"]
            print(f"{source_id}: {results[source_id]['counts']}", flush=True)
    report = {
        "status": "review-only",
        "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sampling": {
            "method": "Reservoir sampling without replacement; independent source-specific seeds",
            "seed": SEED,
            "all_record_limit": 100,
            "flagged_record_limit": 20,
            "numbering": "One-based CSV data rows after the header, not physical file lines.",
            "human_review_complete": False,
        },
        "sources": results,
        "findings": {"file": "findings.jsonl", "sha256": sha256_file(stage / "findings.jsonl")},
        "limitations": [
            "Raw CSV rows are audited because the earlier extracted text flattens fields and record boundaries.",
            "Samples are references only and have not been manually reviewed.",
            "Normalized full-field exact matches are possible duplicates, not cross-source or near-duplicate checks.",
            "Character checks do not establish text quality, privacy, permissions, source grouping or leakage.",
            "No dataset, source right, split or training use is approved by this audit.",
        ],
    }
    write_json(stage / "manifest.json", report)
    stage.rename(output)
    return report


if __name__ == "__main__":
    audit()
