"""Reconcile every v2 Dakshina candidate and held reference against v1."""

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from prepare_indiccorpv2_candidate import sha256_file, write_json


ROOT = Path(r"E:\TeluguLLM")
V2 = ROOT / "03_clean" / "dakshina-train-candidate-v2"
OUTPUT = V2 / "validation.json"
KINDS = ("native_wikipedia", "transliteration_lexicon")


def validate(candidate_dir, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    manifest_path = candidate_dir / "manifest.json"
    manifest_hash = sha256_file(manifest_path)
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    if m["training_ready"] is not False:
        raise ValueError("Unexpected candidate status")
    v1_path = Path(m["source_manifest"])
    audit_path = Path(m["overlap_audit"])
    if sha256_file(v1_path) != m["source_manifest_sha256"] or sha256_file(audit_path) != m["overlap_audit_sha256"]:
        raise ValueError("Source manifest or audit changed")
    v1 = json.loads(v1_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    expected = defaultdict(set)
    for kind, reason in (("overlap", "heldout_exact_overlap"), ("privacy", "privacy_indicator")):
        info = audit["outputs"][kind]
        path = audit_path.parent / info["file"]
        if sha256_file(path) != info["sha256"]:
            raise ValueError("Audit findings changed")
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                expected[(row["candidate"], row["candidate_line"])].add(reason)
    review_path = candidate_dir / m["review"]["file"]
    if sha256_file(review_path) != m["review"]["sha256"]:
        raise ValueError("Review index checksum mismatch")
    review = {}
    with review_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["candidate"], row["v1_line"])
            if key in review:
                raise ValueError("Duplicate review reference")
            review[key] = set(row["reasons"])
    if dict(expected) != review or len(review) != m["review"]["records"]:
        raise ValueError("Review index does not match audit")
    counts = {}
    for kind in KINDS:
        original_meta, current_meta = v1["datasets"][kind], m["datasets"][kind]
        original = v1_path.parent / original_meta["output"]
        current = candidate_dir / current_meta["output"]
        if sha256_file(original) != original_meta["output_sha256"] or sha256_file(current) != current_meta["output_sha256"]:
            raise ValueError(f"Candidate checksum mismatch: {kind}")
        source_count = kept = held = 0
        with original.open("rb") as src, current.open("rb") as dst:
            for source_count, line in enumerate(src, 1):
                if (kind, source_count) in expected:
                    held += 1
                else:
                    if next(dst, None) != line:
                        raise ValueError(f"Kept record mismatch: {kind}:{source_count}")
                    kept += 1
            if next(dst, None) is not None:
                raise ValueError(f"Extra candidate rows: {kind}")
        recorded = current_meta["counts"]
        if (source_count, kept, held) != (recorded["input_records"], recorded["candidate_records"], recorded["review_records"]):
            raise ValueError(f"Candidate counts mismatch: {kind}")
        if source_count != original_meta["counts"]["records"]:
            raise ValueError(f"Original candidate count mismatch: {kind}")
        if sha256_file(original) != original_meta["output_sha256"] or sha256_file(current) != current_meta["output_sha256"]:
            raise ValueError(f"Candidate changed during validation: {kind}")
        counts[kind] = {"input": source_count, "kept": kept, "review": held}
    if sha256_file(manifest_path) != manifest_hash or sha256_file(audit_path) != m["overlap_audit_sha256"]:
        raise ValueError("Manifest or audit changed during validation")
    result = {"status": "passed", "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "candidate_manifest_sha256": manifest_hash, "counts": counts,
              "scope": "Reconcile every v1 row byte-for-byte with v2 or the exact audit-derived review index; not a training approval."}
    write_json(output, result)
    return result


if __name__ == "__main__":
    print(json.dumps(validate(V2, OUTPUT)["counts"]))
