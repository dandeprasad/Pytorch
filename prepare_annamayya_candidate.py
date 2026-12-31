"""Prepare a traceable, review-only candidate from the IEEE song extraction."""

import hashlib
import json
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from prepare_indiccorpv2_candidate import sha256_file, write_json


WORKSPACE = Path(r"E:\TeluguLLM")
EXTRACTION = WORKSPACE / "02_extracted" / "songs-inbox-extraction-2026-12-30"
AUDIT = WORKSPACE / "manifests" / "song-quality-audit-2026-12-31.json"
OUTPUT = WORKSPACE / "03_clean" / "ieee-annamayya-candidate-v1"
SOURCE_URL = "https://ieee-dataport.org/open-access/annamayya-lyrical-dataset-carnatic-raga-and-genre-details"


def prepare(extraction, audit_path, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    extraction_manifest_path = extraction / "manifest.json"
    extraction_manifest = json.loads(extraction_manifest_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if (extraction_manifest["status"] != "complete_review_only"
            or extraction_manifest["training_ready"] is not False
            or audit["status"] != "review-only" or audit["training_ready"] is not False):
        raise ValueError("Unexpected extraction or audit readiness status")
    if audit["extraction_manifest_sha256"] != sha256_file(extraction_manifest_path):
        raise ValueError("Audit does not match the extraction manifest")
    meta = extraction_manifest["annamayya"]
    source = extraction / "annamayya" / "songs.jsonl"
    if (sha256_file(source) != meta["output_sha256"]
            or audit["collections"]["annamayya"]["input_sha256"] != meta["output_sha256"]):
        raise ValueError("Extracted song checksum mismatch")
    original = Path(meta["source_file"])
    if sha256_file(original) != meta["source_file_sha256"]:
        raise ValueError("Original song file checksum mismatch")

    findings = {}
    for row in audit["findings"]:
        if row["collection"] != "annamayya":
            continue
        line = row["extracted_line"]
        if line in findings:
            raise ValueError(f"Duplicate audit finding at line {line}")
        findings[line] = row
    expected_findings = audit["collections"]["annamayya"]["counts"]["records_with_findings"]
    if len(findings) != expected_findings:
        raise ValueError("Audit finding count mismatch")
    duplicates = {}
    for group in audit["possible_exact_duplicate_groups"]:
        for row in group["records"]:
            if row["collection"] != "annamayya":
                continue
            line = row["extracted_line"]
            if line in duplicates:
                raise ValueError(f"Duplicate duplicate-group entry at line {line}")
            duplicates[line] = row

    stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    print(f"Writing candidate to {stage}", flush=True)
    counts = Counter()
    seen_ids = set()
    seen_findings = set()
    seen_duplicates = set()
    with source.open(encoding="utf-8") as input_stream, \
            (stage / "songs.jsonl").open("x", encoding="utf-8", newline="\n") as kept, \
            (stage / "review.jsonl").open("x", encoding="utf-8", newline="\n") as review:
        for line_number, line in enumerate(input_stream, 1):
            row = json.loads(line)
            identity = str(row["source_row_id"])
            if identity in seen_ids:
                raise ValueError(f"Duplicate source row ID: {identity}")
            seen_ids.add(identity)
            if hashlib.sha256(row["text"].encode("utf-8")).hexdigest() != row["text_sha256"]:
                raise ValueError(f"Invalid source text hash at line {line_number}")
            flags = []
            if line_number in findings:
                finding = findings[line_number]
                if finding["source_id"] != identity:
                    raise ValueError(f"Audit identity mismatch at line {line_number}")
                flags.extend(finding["flags"])
                seen_findings.add(line_number)
            if line_number in duplicates:
                if duplicates[line_number]["source_id"] != identity:
                    raise ValueError(f"Duplicate-group identity mismatch at line {line_number}")
                flags.append("possible_exact_duplicate")
                seen_duplicates.add(line_number)
            if len(flags) != len(set(flags)):
                raise ValueError(f"Repeated audit flag at line {line_number}")
            record = {**row, "extracted_line": line_number, "automated_review_flags": flags}
            target = review if flags else kept
            target.write(json.dumps(record, ensure_ascii=False) + "\n")
            counts["input_rows"] += 1
            if flags:
                counts["review_rows"] += 1
                counts.update(flags)
            else:
                counts["candidate_rows"] += 1
    if counts["input_rows"] != meta["records"] or counts["input_rows"] != audit["collections"]["annamayya"]["counts"]["records"]:
        raise ValueError("Input record count differs from source or audit")
    if seen_findings != set(findings) or seen_duplicates != set(duplicates):
        raise ValueError("Audit refers to missing source positions")
    if sha256_file(source) != meta["output_sha256"] or sha256_file(original) != meta["source_file_sha256"]:
        raise ValueError("Song source changed during processing")
    manifest = {
        "source_id": "ieee-annamayya-lyrical",
        "status": "candidate-pending-quality-and-rights-review",
        "training_ready": False,
        "split": None,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_url": SOURCE_URL,
        "dataset_doi": "https://doi.org/10.21227/qnxd-yv43",
        "dataset_citation_authors": ["Pradeep Miriyala", "Dileep Miriyala"],
        "dataset_license": "CC BY 4.0, as listed by IEEE DataPort",
        "dataset_license_url": "https://creativecommons.org/licenses/by/4.0/",
        "credited_upstream_source": "https://www.tirumala.org/AnnamacharyaSankeerthanas.aspx",
        "extraction_manifest": str(extraction_manifest_path),
        "extraction_manifest_sha256": sha256_file(extraction_manifest_path),
        "extracted_input": str(source),
        "extracted_input_sha256": meta["output_sha256"],
        "original_input": str(original),
        "original_input_sha256": meta["source_file_sha256"],
        "audit": str(audit_path),
        "audit_sha256": sha256_file(audit_path),
        "preparation_script": str(Path(__file__).resolve()),
        "preparation_script_sha256": sha256_file(Path(__file__)),
        "counts": dict(counts),
        "outputs": {
            "songs.jsonl": {"sha256": sha256_file(stage / "songs.jsonl")},
            "review.jsonl": {"sha256": sha256_file(stage / "review.jsonl")},
        },
        "processing": [
            "Preserve each extracted record and add its source line and existing automated audit findings.",
            "Separate records with audit findings or possible exact-duplicate matches for review; do not delete records.",
        ],
        "limitations": [
            "Unflagged records have not all been individually reviewed and are not approved for training.",
            "The user reported that a few viewed examples looked good; no individual sample decisions were recorded.",
            "The license is the IEEE dataset's stated license; the source edition and applicable terms require review.",
            "Near duplicates, related works, other collections, privacy, grouping and benchmark leakage remain unchecked.",
            "No training, validation or test split has been assigned.",
        ],
    }
    write_json(stage / "manifest.json", manifest)
    stage.rename(output)
    print(json.dumps(manifest["counts"]), flush=True)
    return manifest


if __name__ == "__main__":
    prepare(EXTRACTION, AUDIT, OUTPUT)
