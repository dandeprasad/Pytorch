"""Create and verify review-only Samanantar split references."""

import bisect
import json
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from prepare_indiccorpv2_candidate import sha256_file, write_json
from propose_sangraha_splits import assignment


ROOT = Path(r"E:\TeluguLLM")
SOURCE = ROOT / "03_clean" / "samanantar-parallel-candidate-v1" / "manifest.json"
GROUPS = ROOT / "manifests" / "samanantar-review-components-2026-12-31"
HOLDS = ROOT / "manifests" / "candidate-review-holds-2026-12-31" / "samanantar"
ARC = ROOT / "manifests" / "arc-exact-overlap-2026-12-31" / "samanantar.json"
OUTPUT = ROOT / "04_splits" / "review-only" / "samanantar-proposal-2026-12-31"
SEED = "telugullm-samanantar-2026-12-31"
CODES = {"proposed_train": 0, "proposed_validation": 1, "proposed_test": 2, "held_for_review": 3}


def load_evidence(source_path, groups_dir, holds_dir, arc_path):
    source_hash = sha256_file(source_path)
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if source["source_id"] != "ai4bharat-samanantar" or source["training_ready"] is not False:
        raise ValueError("Unexpected Samanantar candidate")
    shards, offsets, index, total = source["shards"], [], {}, 0
    for item in shards:
        name, count = item["output"], item["records"]
        if Path(name).name != name or name in index or type(count) is not int or count < 1:
            raise ValueError("Invalid candidate shard")
        index[name] = len(offsets)
        offsets.append(total)
        total += count
    if total != source["counts"]["records"]:
        raise ValueError("Candidate total mismatch")
    if not source["raw_files_verified_against_historical_checksums"] or any(
        not Path(item["path"]).name.startswith("train-")
        for item in source["raw_files_verified_against_historical_checksums"]
    ):
        raise ValueError("Unexpected original source partition")
    reports = {"groups": groups_dir / "manifest.json", "holds": holds_dir / "manifest.json", "arc": arc_path,
               "candidate_validation": source_path.parent / "validation.json"}
    evidence = {key: {"path": str(path), "sha256": sha256_file(path)} for key, path in reports.items()}
    data = {key: json.loads(path.read_text(encoding="utf-8")) for key, path in reports.items()}
    for key in ("groups", "holds", "arc"):
        if data[key]["training_ready"] is not False or data[key]["candidate_manifest_sha256"] != source_hash:
            raise ValueError(f"Incompatible evidence: {key}")
    if (data["candidate_validation"]["status"] != "verified"
            or data["candidate_validation"]["validated_records"] != total
            or data["arc"]["counts"]["records"] != total
            or data["arc"]["counts"]["matching_fields"] != 0):
        raise ValueError("Invalid candidate validation or ARC overlap")

    def checked_file(key, path, digest):
        if sha256_file(path) != digest:
            raise ValueError(f"Evidence checksum mismatch: {path}")
        evidence[key] = {"path": str(path), "sha256": digest}
        return path

    group_meta = data["groups"]["components"]
    group_file = checked_file("components", groups_dir / group_meta["file"], group_meta["sha256"])
    hold_meta = data["holds"]["review"]
    hold_file = checked_file("hold_references", holds_dir / hold_meta["file"], hold_meta["sha256"])
    for name, info in data["holds"]["audit_reports"].items():
        checked_file(name + "_report", Path(info["manifest"]), info["sha256"])
        checked_file(name + "_findings", Path(info["findings"]), info["findings_sha256"])
    for name, info in data["groups"]["inputs"].items():
        checked_file(name + "_report", Path(info["manifest"]), info["sha256"])
        checked_file(name + "_groups", Path(info["groups"]), info["groups_sha256"])

    def position(name, line):
        if name not in index or type(line) is not int or not 1 <= line <= shards[index[name]]["records"]:
            raise ValueError("Invalid record reference")
        return offsets[index[name]] + line - 1

    holds = set()
    with hold_file.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            path = Path(row["candidate_file"])
            if path.parent != source_path.parent or not row["reasons"]:
                raise ValueError("Invalid hold reference")
            value = position(path.name, row["record_number"])
            if value in holds:
                raise ValueError("Duplicate hold reference")
            holds.add(value)
    if len(holds) != data["holds"]["counts"]["held_records"]:
        raise ValueError("Hold count mismatch")
    return source, source_hash, evidence, data["groups"]["counts"], group_file, holds, offsets, position


def reference(shards, offsets, position):
    shard = bisect.bisect_right(offsets, position) - 1
    return shards[shard]["output"], position - offsets[shard] + 1


def group_assignments(source, group_file, group_counts, holds, offsets, position):
    shards = source["shards"]
    codes = bytearray([255]) * source["counts"]["records"]
    counts = Counter()
    with group_file.open(encoding="utf-8") as stream:
        for line in stream:
            refs = json.loads(line)["records"]
            positions = [position(ref["shard"], ref["line"]) for ref in refs]
            if len(positions) < 2 or len(positions) != len(set(positions)) or any(codes[p] != 255 for p in positions):
                raise ValueError("Invalid or overlapping components")
            anchor = reference(shards, offsets, min(positions))
            code = 3 if any(p in holds for p in positions) else assignment(anchor, SEED)
            for p in positions:
                codes[p] = code
            counts["components"] += 1
            counts["records_in_components"] += len(positions)
    for key in ("components", "records_in_components"):
        if counts[key] != group_counts[key]:
            raise ValueError(f"Component count mismatch: {key}")
    return codes


def verify_inputs(source_path, source_hash, evidence):
    if sha256_file(source_path) != source_hash:
        raise ValueError("Candidate manifest changed")
    for info in evidence.values():
        if sha256_file(Path(info["path"])) != info["sha256"]:
            raise ValueError(f"Evidence changed: {info['path']}")


def propose(source_path, groups_dir, holds_dir, arc_path, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    source, source_hash, evidence, group_counts, group_file, holds, offsets, position = load_evidence(
        source_path, groups_dir, holds_dir, arc_path)
    codes = group_assignments(source, group_file, group_counts, holds, offsets, position)
    totals = Counter({name: 0 for name in CODES})
    outputs = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as temp:
        stage = Path(temp)
        for shard_index, item in enumerate(source["shards"]):
            name, size, offset = item["output"], item["records"], offsets[shard_index]
            candidate = source_path.parent / name
            if sha256_file(candidate) != item["output_sha256"]:
                raise ValueError(f"Candidate checksum mismatch: {candidate}")
            shard_codes = bytearray(size)
            for i in range(size):
                global_position = offset + i
                code = codes[global_position]
                if code == 255:
                    code = 3 if global_position in holds else assignment((name, i + 1), SEED)
                shard_codes[i] = code
            for name_code, code in CODES.items():
                totals[name_code] += shard_codes.count(code)
            filename = name + ".assignments.parquet"
            pq.write_table(pa.table({"assignment": pa.array(shard_codes, type=pa.uint8())}), stage / filename,
                           compression="zstd")
            if sha256_file(candidate) != item["output_sha256"]:
                raise ValueError(f"Candidate changed: {candidate}")
            outputs.append({"candidate_shard": name, "candidate_sha256": item["output_sha256"], "rows": size,
                            "file": filename, "sha256": sha256_file(stage / filename)})
            print(f"Samanantar proposal: {len(outputs)}/{len(source['shards'])} shards", flush=True)
        if sum(totals.values()) != source["counts"]["records"]:
            raise ValueError("Assignment total mismatch")
        verify_inputs(source_path, source_hash, evidence)
        report = {
            "status": "proposed-reference-assignments-only", "training_ready": False,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": "samanantar", "license": source["license"], "commercial_use": False,
            "candidate_manifest": str(source_path), "candidate_manifest_sha256": source_hash,
            "evidence": evidence, "seed": SEED, "codes": CODES, "counts": dict(totals),
            "directly_held_records": len(holds), "outputs": outputs,
            "reference_format": "Each assignment row corresponds to the same one-based JSONL row in the named candidate shard.",
            "source_partition": "All candidate records derive from the source's train-labeled files. Proposed validation and test are internal subsets, not official source validation or test.",
            "method": "Hash seed and canonical candidate reference into 90/5/5 buckets; components share an anchor. Hold all indexed findings and their components.",
            "limitations": [
                "Provisional references only; no records are approved for training.",
                "Hold indexes do not filter the candidate automatically. No text is copied or deleted.",
                "Known grouping links are incomplete, and common phrases may connect unrelated records.",
                "Near-duplicates, cross-source relations, alignment, rights and comprehensive privacy checks remain.",
                "Source text is noncommercial; these are not official source validation or test sets.",
            ],
        }
        write_json(stage / "manifest.json", report)
        stage.rename(output)
    return report


def validate(source_path, groups_dir, holds_dir, arc_path, proposal):
    output = proposal / "validation.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    report_path = proposal / "manifest.json"
    report_hash = sha256_file(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    source, source_hash, evidence, group_counts, group_file, holds, offsets, position = load_evidence(
        source_path, groups_dir, holds_dir, arc_path)
    if (report["status"] != "proposed-reference-assignments-only" or report["training_ready"] is not False
            or report["candidate_manifest_sha256"] != source_hash or report["evidence"] != evidence
            or report["seed"] != SEED or report["codes"] != CODES or report["directly_held_records"] != len(holds)):
        raise ValueError("Proposal or evidence does not match")
    codes = group_assignments(source, group_file, group_counts, holds, offsets, position)
    entries = {item["candidate_shard"]: item for item in report["outputs"]}
    if len(entries) != len(report["outputs"]) or set(entries) != {item["output"] for item in source["shards"]}:
        raise ValueError("Missing or repeated proposal shards")
    counts = Counter({name: 0 for name in CODES})
    for shard_index, item in enumerate(source["shards"]):
        name, size, offset = item["output"], item["records"], offsets[shard_index]
        meta = entries[name]
        if (meta["rows"] != size or meta["candidate_sha256"] != item["output_sha256"]
                or Path(meta["file"]).name != meta["file"]):
            raise ValueError("Incorrect assignment metadata")
        candidate, path = source_path.parent / name, proposal / meta["file"]
        if sha256_file(candidate) != item["output_sha256"] or sha256_file(path) != meta["sha256"]:
            raise ValueError(f"Candidate or assignment checksum mismatch: {name}")
        number = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=["assignment"]):
            for value in batch.column(0).to_pylist():
                p = offset + number
                if number >= size:
                    raise ValueError(f"Too many assignments: {name}")
                expected = codes[p]
                if expected == 255:
                    expected = 3 if p in holds else assignment((name, number + 1), SEED)
                if value != expected:
                    raise ValueError(f"Invalid assignment: {name}:{number + 1}")
                counts[next(key for key, code in CODES.items() if code == value)] += 1
                number += 1
        if number != size or sha256_file(path) != meta["sha256"]:
            raise ValueError(f"Assignment count or stability mismatch: {name}")
        print(f"Samanantar verified: {shard_index + 1}/{len(source['shards'])} shards", flush=True)
    if dict(counts) != report["counts"]:
        raise ValueError("Assignment counts mismatch")
    eligible = sum(counts[name] for name in ("proposed_train", "proposed_validation", "proposed_test"))
    if not eligible:
        raise ValueError("No provisional assignments")
    ratios = {name: counts[name] / eligible for name in ("proposed_train", "proposed_validation", "proposed_test")}
    if eligible >= 100000 and any(abs(ratios[name] - target) > 0.005 for name, target in (
            ("proposed_train", 0.9), ("proposed_validation", 0.05), ("proposed_test", 0.05))):
        raise ValueError("Proposed split ratios exceed the 0.5 percentage point tolerance")
    verify_inputs(source_path, source_hash, evidence)
    if sha256_file(report_path) != report_hash:
        raise ValueError("Proposal changed during validation")
    result = {
        "status": "verified-provisional-assignments-only", "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "proposal_manifest_sha256": report_hash, "counts": dict(counts),
        "eligible_records": eligible, "ratios": ratios, "tolerance_percentage_points": 0.5,
        "limitations": [
            "Verifies known component boundaries, indexed holds, exact assignments and ratios only.",
            "Does not establish no near-duplicate or cross-source leakage, rights or privacy safety.",
            "Internal validation and test subsets are derived from source train, not official held-out sets.",
        ],
    }
    write_json(output, result)
    return result


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2 or sys.argv[1] not in ("propose", "validate"):
        raise SystemExit("Usage: python propose_samanantar_splits.py <propose|validate>")
    function = propose if sys.argv[1] == "propose" else validate
    print(json.dumps(function(SOURCE, GROUPS, HOLDS, ARC, OUTPUT)))
