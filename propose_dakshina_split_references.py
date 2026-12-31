"""Index Dakshina train references and preserve selected official held-out sets."""

import hashlib
import json
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from prepare_indiccorpv2_candidate import sha256_file, write_json


ROOT = Path(r"E:\TeluguLLM")
SOURCE = ROOT / "03_clean" / "dakshina-train-candidate-v2" / "manifest.json"
OUTPUT = ROOT / "04_splits" / "review-only" / "dakshina-source-boundaries-2026-12-31"
KINDS = ("native_wikipedia", "transliteration_lexicon")
CODES = {"proposed_source_train": 0, "held_for_review": 3}


def load_evidence(source_path):
    source_hash = sha256_file(source_path)
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if source["source_id"] != "google-dakshina" or source["split"] != "train" or source["training_ready"] is not False:
        raise ValueError("Unexpected Dakshina candidate")
    v1_path = Path(source["source_manifest"])
    audit_path = Path(source["overlap_audit"])
    validation_path = source_path.parent / "validation.json"
    evidence = {}
    for key, path in (("v1", v1_path), ("heldout_audit", audit_path), ("candidate_validation", validation_path)):
        evidence[key] = {"path": str(path), "sha256": sha256_file(path)}
    if (evidence["v1"]["sha256"] != source["source_manifest_sha256"]
            or evidence["heldout_audit"]["sha256"] != source["overlap_audit_sha256"]):
        raise ValueError("Candidate evidence checksum mismatch")
    v1, audit, validation = [json.loads(path.read_text(encoding="utf-8")) for path in
                              (v1_path, audit_path, validation_path)]
    if (v1["source_id"] != "google-dakshina" or v1["split"] != "train"
            or v1["training_ready"] is not False or audit["training_ready"] is not False
            or audit["candidate_manifest_sha256"] != source["source_manifest_sha256"]
            or validation["status"] != "passed" or validation["candidate_manifest_sha256"] != source_hash):
        raise ValueError("Incompatible source validation or held-out audit")
    for kind in KINDS:
        raw_name = Path(v1["datasets"][kind]["source"]["path"]).name
        if ".train." not in raw_name:
            raise ValueError(f"Unexpected source partition: {kind}")
        counts = source["datasets"][kind]["counts"]
        actual = validation["counts"][kind]
        if (counts["input_records"] != counts["candidate_records"] + counts["review_records"]
                or actual["input"] != counts["input_records"] or actual["kept"] != counts["candidate_records"]
                or actual["review"] != counts["review_records"]):
            raise ValueError(f"Candidate validation counts mismatch: {kind}")
    review_path = source_path.parent / source["review"]["file"]
    if sha256_file(review_path) != source["review"]["sha256"]:
        raise ValueError("Earlier review references changed")
    evidence["prior_review"] = {"path": str(review_path), "sha256": source["review"]["sha256"]}
    seen = set()
    with review_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            kind, number = row["candidate"], row["v1_line"]
            if (kind not in KINDS or type(number) is not int or
                    not 1 <= number <= source["datasets"][kind]["counts"]["input_records"]
                    or (kind, number) in seen or not row["reasons"]):
                raise ValueError("Invalid earlier review reference")
            seen.add((kind, number))
    if len(seen) != source["review"]["records"]:
        raise ValueError("Earlier review reference count mismatch")
    for kind in KINDS:
        if sum(1 for entry in seen if entry[0] == kind) != source["datasets"][kind]["counts"]["review_records"]:
            raise ValueError(f"Earlier review type count mismatch: {kind}")
    for info in audit["heldout"].values():
        if sha256_file(Path(info["path"])) != info["sha256"]:
            raise ValueError(f"Held-out file changed: {info['path']}")
    return source, source_hash, audit["heldout"], evidence


def codes_for_candidate(path, meta):
    digest, codes, flags = hashlib.sha256(), bytearray(), Counter()
    previous_source_line = 0
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            quality = row["quality_flags"]
            source_line = row["source_line"]
            if (not isinstance(quality, list) or any(not isinstance(flag, str) for flag in quality)
                    or type(source_line) is not int or not previous_source_line < source_line <= meta["counts"]["input_records"]):
                raise ValueError(f"Invalid record provenance or quality flags: {path}:{len(codes) + 1}")
            previous_source_line = source_line
            flags.update(set(quality))
            codes.append(CODES["held_for_review"] if quality else CODES["proposed_source_train"])
    if (len(codes) != meta["counts"]["candidate_records"] or digest.hexdigest() != meta["output_sha256"]
            or sha256_file(path) != meta["output_sha256"]):
        raise ValueError(f"Candidate checksum, count or stability failure: {path}")
    return codes, flags


def verify_evidence(source_path, source_hash, evidence, heldout):
    if sha256_file(source_path) != source_hash:
        raise ValueError("Candidate manifest changed")
    for item in evidence.values():
        if sha256_file(Path(item["path"])) != item["sha256"]:
            raise ValueError("Candidate evidence changed")
    for item in heldout.values():
        if sha256_file(Path(item["path"])) != item["sha256"]:
            raise ValueError("Held-out file changed")


def propose(source_path, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    source, source_hash, heldout, evidence = load_evidence(source_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    datasets = {}
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as temp:
        stage = Path(temp)
        for kind in KINDS:
            meta = source["datasets"][kind]
            candidate = source_path.parent / meta["output"]
            codes, flags = codes_for_candidate(candidate, meta)
            name = kind + ".assignments.parquet"
            pq.write_table(pa.table({"assignment": pa.array(codes, type=pa.uint8())}), stage / name, compression="zstd")
            datasets[kind] = {
                "candidate": str(candidate), "candidate_sha256": meta["output_sha256"],
                "assignments": name, "assignments_sha256": sha256_file(stage / name), "rows": len(codes),
                "proposed_source_train": codes.count(0), "held_for_quality_review": codes.count(3),
                "quality_flags": dict(flags), "earlier_held_v1_references": meta["counts"]["review_records"],
            }
        verify_evidence(source_path, source_hash, evidence, heldout)
        report = {
            "status": "proposed-source-boundaries-only", "training_ready": False,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "candidate_manifest": str(source_path), "candidate_manifest_sha256": source_hash,
            "license": source["license"], "codes": CODES, "evidence": evidence,
            "datasets": datasets, "selected_heldout_source_files": heldout,
            "reference_format": "Each assignment row corresponds to the same one-based JSONL row in the relevant v2 candidate.",
            "limitations": [
                "Assignments preserve source train origin; no candidate record is approved for training.",
                "Selected development, test and validation sources are referenced, not copied or assigned to training.",
                "Previously held v1 records remain referenced by v2 review.jsonl; no records are deleted.",
                "Source-page grouping, cross-source leakage, near-duplicates, rights and comprehensive privacy checks remain.",
                "Wikipedia validation lacks a historical checksum; its recorded hash is a local baseline only.",
            ],
        }
        write_json(stage / "manifest.json", report)
        stage.rename(output)
    return report


def validate(source_path, output):
    destination = output / "validation.json"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite: {destination}")
    manifest_path = output / "manifest.json"
    digest = sha256_file(manifest_path)
    report = json.loads(manifest_path.read_text(encoding="utf-8"))
    source, source_hash, heldout, evidence = load_evidence(source_path)
    if (report["status"] != "proposed-source-boundaries-only" or report["training_ready"] is not False
            or report["candidate_manifest_sha256"] != source_hash or report["codes"] != CODES
            or report["evidence"] != evidence or report["selected_heldout_source_files"] != heldout):
        raise ValueError("Boundary references do not match evidence")
    results = {}
    for kind in KINDS:
        meta = source["datasets"][kind]
        expected, flags = codes_for_candidate(source_path.parent / meta["output"], meta)
        item = report["datasets"][kind]
        path = output / item["assignments"]
        if (Path(item["assignments"]).name != item["assignments"]
                or item["candidate"] != str(source_path.parent / meta["output"])
                or item["candidate_sha256"] != meta["output_sha256"]
                or item["assignments_sha256"] != sha256_file(path)):
            raise ValueError("Boundary metadata or checksum mismatch")
        observed = pq.read_table(path, columns=["assignment"]).column("assignment").to_pylist()
        if (observed != list(expected) or item["rows"] != len(expected)
                or item["proposed_source_train"] != expected.count(0)
                or item["held_for_quality_review"] != expected.count(3)
                or item["quality_flags"] != dict(flags)
                or item["earlier_held_v1_references"] != meta["counts"]["review_records"]
                or sha256_file(path) != item["assignments_sha256"]):
            raise ValueError("Boundary assignments or counts mismatch")
        results[kind] = {"proposed_source_train": expected.count(0), "held_for_quality_review": expected.count(3),
                         "earlier_held_v1_references": meta["counts"]["review_records"]}
    verify_evidence(source_path, source_hash, evidence, heldout)
    if sha256_file(manifest_path) != digest:
        raise ValueError("Boundary manifest changed")
    result = {"status": "verified-source-boundary-references-only", "training_ready": False,
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "proposal_manifest_sha256": digest,
              "datasets": results, "heldout_files_checked": len(heldout),
              "limitations": ["Does not establish no cross-source leakage, near-duplicates, rights or privacy issues.",
                              "Selected official held-out files are referenced only; no training approval is granted."]}
    write_json(destination, result)
    return result


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2 or sys.argv[1] not in ("propose", "validate"):
        raise SystemExit("Usage: python propose_dakshina_split_references.py <propose|validate>")
    function = propose if sys.argv[1] == "propose" else validate
    print(json.dumps(function(SOURCE, OUTPUT)))
