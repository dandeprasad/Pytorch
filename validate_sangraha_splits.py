"""Verify proposed Sangraha reference assignments without approving training."""

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

from prepare_indiccorpv2_candidate import sha256_file, write_json
from propose_sangraha_splits import ARC, CODES, DAKSHINA, GROUPS, OUTPUT, PRIVACY, QUALITY, SEED, SOURCE, load_inputs


def validate(source_path, groups_dir, quality_dir, privacy_dir, arc_path, dak_dir, proposal):
    output = proposal / "validation.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    manifest_path = proposal / "manifest.json"
    manifest_hash = sha256_file(manifest_path)
    report = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (report["status"] != "proposed-reference-assignments-only" or report["training_ready"] is not False
            or report["seed"] != SEED or report["codes"] != CODES):
        raise ValueError("Unexpected proposal status or assignment scheme")
    source, source_hash, inputs, holds, _, groups = load_inputs(
        source_path, groups_dir, quality_dir, privacy_dir, arc_path, dak_dir)
    if (source_hash != report["candidate_manifest_sha256"] or inputs != report["inputs"]
            or len(holds) != report["directly_flagged_records"]):
        raise ValueError("Proposal evidence differs from current evidence")
    shard_order = {item["output_file"]: i for i, item in enumerate(source["files"])}
    grouped = {}
    for refs in groups:
        anchor = min(refs, key=lambda ref: (shard_order[ref[0]], ref[1]))
        hold = any(ref in holds for ref in refs)
        for ref in refs:
            grouped[ref] = (anchor, hold)
    output_by_shard = {item["candidate_shard"]: item for item in report["outputs"]}
    if len(output_by_shard) != len(report["outputs"]) or set(output_by_shard) != set(shard_order):
        raise ValueError("Missing or repeated proposal shards")

    counts = Counter({name: 0 for name in CODES})
    for source_item in source["files"]:
        name, expected = source_item["output_file"], source_item["output_rows"]
        meta = output_by_shard[name]
        if (meta["rows"] != expected or meta["candidate_sha256"] != source_item["output_sha256"]
                or Path(meta["file"]).name != meta["file"]):
            raise ValueError(f"Invalid proposal shard metadata: {name}")
        candidate = source_path.parent / name
        path = proposal / meta["file"]
        if sha256_file(candidate) != meta["candidate_sha256"] or sha256_file(path) != meta["sha256"]:
            raise ValueError(f"Candidate or proposal checksum mismatch: {name}")
        count = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=["assignment"]):
            for value in batch.column(0).to_pylist():
                count += 1
                ref = (name, count)
                anchor, component_hold = grouped.get(ref, (ref, False))
                if ref in holds or component_hold:
                    expected_code = CODES["held_for_review"]
                else:
                    data = json.dumps([SEED, anchor[0], anchor[1]], ensure_ascii=False,
                                      separators=(",", ":")).encode("utf-8")
                    bucket = int.from_bytes(hashlib.sha256(data).digest()[:8], "big") % 10000
                    expected_code = 0 if bucket < 9000 else 1 if bucket < 9500 else 2
                if value != expected_code:
                    raise ValueError(f"Invalid assignment: {name}:{count}")
                counts[next(key for key, code in CODES.items() if code == value)] += 1
        if count != expected or sha256_file(path) != meta["sha256"]:
            raise ValueError(f"Assignment count or stability mismatch: {name}")
        print(f"verified split proposal: {name}, {count:,} records", flush=True)
    if dict(counts) != report["counts"]:
        raise ValueError("Split counts differ from proposal")
    eligible = sum(counts[name] for name in ("proposed_train", "proposed_validation", "proposed_test"))
    if not eligible:
        raise ValueError("No provisional assignments")
    ratios = {name: counts[name] / eligible for name in ("proposed_train", "proposed_validation", "proposed_test")}
    if eligible >= 100000 and any(abs(ratios[name] - target) > 0.002 for name, target in (
            ("proposed_train", 0.9), ("proposed_validation", 0.05), ("proposed_test", 0.05))):
        raise ValueError("Proposed split ratios exceed the 0.2 percentage point tolerance")
    if sha256_file(manifest_path) != manifest_hash or sha256_file(source_path) != source_hash:
        raise ValueError("Manifest changed during verification")
    for info in inputs.values():
        if sha256_file(Path(info["path"])) != info["sha256"]:
            raise ValueError("Evidence changed during verification")
    result = {
        "status": "verified-provisional-assignments-only", "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "proposal_manifest_sha256": manifest_hash, "counts": dict(counts),
        "eligible_records": eligible, "ratios": ratios, "tolerance_percentage_points": 0.2,
        "limitations": [
            "Verifies assignment integrity, reported grouping constraints and specified holds only.",
            "No near-duplicate, cross-source, rights or comprehensive privacy clearance is implied.",
            "No data has been approved for training or placed into 04_splits.",
        ],
    }
    write_json(output, result)
    return result


if __name__ == "__main__":
    print(json.dumps(validate(SOURCE, GROUPS, QUALITY, PRIVACY, ARC, DAKSHINA, OUTPUT)))
