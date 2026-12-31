"""Extend the Annamayya review candidate with possible same-title groups."""

import heapq
import json
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from prepare_indiccorpv2_candidate import sha256_file, write_json


WORKSPACE = Path(r"E:\TeluguLLM")
PARENT = WORKSPACE / "03_clean" / "ieee-annamayya-candidate-v1"
AUDIT = WORKSPACE / "manifests" / "song-title-grouping-audit-2026-12-31.json"
VALIDATION = WORKSPACE / "manifests" / "song-title-grouping-audit-2026-12-31.validation.json"
OUTPUT = WORKSPACE / "03_clean" / "ieee-annamayya-candidate-v2"


def records(path, flagged):
    last = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["extracted_line"] <= last or bool(row["automated_review_flags"]) != flagged:
                raise ValueError(f"Unordered or incorrectly separated input: {path}")
            last = row["extracted_line"]
            yield row


def prepare(parent, audit_path, validation_path, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    manifest_path = parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    parent_validation = json.loads((parent / "validation.json").read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if (manifest["training_ready"] is not False or parent_validation["status"] != "passed"
            or parent_validation["manifest_sha256"] != sha256_file(manifest_path)):
        raise ValueError("Parent candidate is not independently validated")
    if (audit["training_ready"] is not False or validation["status"] != "passed"
            or validation["audit_sha256"] != sha256_file(audit_path)
            or audit["prior_audit_sha256"] != manifest["audit_sha256"]):
        raise ValueError("Title audit is not validated against the parent source audit")
    for name, info in manifest["outputs"].items():
        if sha256_file(parent / name) != info["sha256"]:
            raise ValueError(f"Parent candidate checksum mismatch: {name}")
    matches = {}
    for group in audit["matching_title_groups"]:
        for ref in group["records"]:
            if ref["collection"] != "annamayya":
                continue
            number = ref["extracted_line"]
            if number in matches:
                raise ValueError(f"Repeated title group position: {number}")
            matches[number] = ref["source_id"]

    stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    print(f"Writing candidate to {stage}", flush=True)
    counts = Counter()
    seen_matches = set()
    ordered = heapq.merge(records(parent / "songs.jsonl", False),
                          records(parent / "review.jsonl", True),
                          key=lambda row: row["extracted_line"])
    with (stage / "songs.jsonl").open("x", encoding="utf-8", newline="\n") as kept, \
            (stage / "review.jsonl").open("x", encoding="utf-8", newline="\n") as review:
        for row in ordered:
            number = row["extracted_line"]
            if number != counts["input_rows"] + 1:
                raise ValueError(f"Missing or duplicate extracted position: {number}")
            flags = list(row["automated_review_flags"])
            if number in matches:
                if matches[number] != str(row["source_row_id"]) or "matching_normalized_title" in flags:
                    raise ValueError(f"Title group identity or flag mismatch: {number}")
                flags.append("matching_normalized_title")
                seen_matches.add(number)
            row["automated_review_flags"] = flags
            (review if flags else kept).write(json.dumps(row, ensure_ascii=False) + "\n")
            counts["input_rows"] += 1
            if flags:
                counts["review_rows"] += 1
                counts.update(flags)
            else:
                counts["candidate_rows"] += 1
    if seen_matches != set(matches) or counts["input_rows"] != manifest["counts"]["input_rows"]:
        raise ValueError("Title references or parent record count do not reconcile")
    for name, info in manifest["outputs"].items():
        if sha256_file(parent / name) != info["sha256"]:
            raise ValueError(f"Parent candidate changed during processing: {name}")
    result = {
        "source_id": manifest["source_id"],
        "status": "candidate-pending-quality-and-rights-review",
        "training_ready": False,
        "split": None,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "supersedes_for_review": str(parent),
        "parent_manifest": str(manifest_path),
        "parent_manifest_sha256": sha256_file(manifest_path),
        "title_audit": str(audit_path),
        "title_audit_sha256": sha256_file(audit_path),
        "title_audit_validation": str(validation_path),
        "title_audit_validation_sha256": sha256_file(validation_path),
        "source_url": manifest["source_url"],
        "dataset_doi": manifest["dataset_doi"],
        "dataset_citation_authors": manifest["dataset_citation_authors"],
        "dataset_license": manifest["dataset_license"],
        "dataset_license_url": manifest["dataset_license_url"],
        "credited_upstream_source": manifest["credited_upstream_source"],
        "preparation_script": str(Path(__file__).resolve()),
        "preparation_script_sha256": sha256_file(Path(__file__)),
        "counts": dict(counts),
        "outputs": {
            "songs.jsonl": {"sha256": sha256_file(stage / "songs.jsonl")},
            "review.jsonl": {"sha256": sha256_file(stage / "review.jsonl")},
        },
        "processing": [
            "Preserve parent records and existing audit flags in extracted-source order.",
            "Add a review flag for each possible same-title group and hold all flagged records separately.",
        ],
        "limitations": [
            "Matching normalized titles do not prove that records are duplicate works.",
            "Different titles may describe the same work; near duplicates and benchmark leakage remain unchecked.",
            "Unflagged records are not all individually reviewed and are not approved for training.",
            "Source edition rights, attribution, privacy and cross-source grouping require review.",
            "No training, validation or test split has been assigned.",
        ],
    }
    write_json(stage / "manifest.json", result)
    stage.rename(output)
    print(json.dumps(result["counts"]), flush=True)
    return result


if __name__ == "__main__":
    prepare(PARENT, AUDIT, VALIDATION, OUTPUT)
