"""Prepare local IndicCorp train-only data for explicitly limited testing."""

import json
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from audit_indiccorp_content_groups import load_source
from prepare_indiccorpv2_candidate import sha256_file, write_json


ROOT = Path(r"E:\TeluguLLM")
SOURCE = ROOT / "03_clean" / "indiccorpv2-candidate-v1" / "manifest.json"
GROUPING = ROOT / "manifests" / "indiccorpv2-content-groups-2026-12-31"
HOLDS = ROOT / "manifests" / "candidate-review-holds-2026-12-31" / "indiccorpv2"
ARC = ROOT / "manifests" / "arc-exact-overlap-2026-12-31" / "indiccorpv2.json"
OUTPUT = ROOT / "04_splits" / "testing-only" / "indiccorpv2-train-2026-12-31"
CODES = {"testing_train": 0, "held_for_review": 3}


def load_evidence(source_path, grouping_dir, holds_dir, arc_path):
    source, source_hash, shards, validation_path, validation_hash = load_source(source_path)
    evidence = {
        "candidate_manifest": {"path": str(source_path), "sha256": source_hash},
        "candidate_validation": {"path": str(validation_path), "sha256": validation_hash},
    }

    def checked(label, path, digest=None):
        actual = sha256_file(path)
        if digest is not None and actual != digest:
            raise ValueError(f"Evidence changed: {path}")
        evidence[label] = {"path": str(path), "sha256": actual}
        return json.loads(path.read_text(encoding="utf-8"))

    group_path = grouping_dir / "manifest.json"
    grouping = checked("grouping", group_path)
    validation = checked("grouping_validation", grouping_dir / "validation.json")
    if (grouping["status"] != "review-only-content-groups" or grouping["training_ready"] is not False
            or grouping["candidate_manifest_sha256"] != source_hash or grouping["shards"] != shards
            or validation["status"] != "verified-recomputed-content-groups-only"
            or validation["training_ready"] is not False
            or validation["grouping_manifest_sha256"] != evidence["grouping"]["sha256"]
            or validation["counts"] != grouping["counts"]):
        raise ValueError("Incompatible content grouping")
    for name in ("edges.parquet", "members.parquet"):
        path = grouping_dir / name
        expected = grouping["outputs"][name]["sha256"]
        if sha256_file(path) != expected:
            raise ValueError(f"Content grouping changed: {name}")
        evidence[name] = {"path": str(path), "sha256": expected}
    hold_manifest = checked("hold_manifest", holds_dir / "manifest.json")
    if hold_manifest["training_ready"] is not False or hold_manifest["candidate_manifest_sha256"] != source_hash:
        raise ValueError("Incompatible hold references")
    for name, info in hold_manifest["audit_reports"].items():
        checked(name + "_report", Path(info["manifest"]), info["sha256"])
        path = Path(info["findings"])
        if sha256_file(path) != info["findings_sha256"]:
            raise ValueError(f"Hold findings changed: {name}")
        evidence[name + "_findings"] = {"path": str(path), "sha256": info["findings_sha256"]}
    hold_meta = hold_manifest["review"]
    hold_path = holds_dir / hold_meta["file"]
    if Path(hold_meta["file"]).name != hold_meta["file"] or sha256_file(hold_path) != hold_meta["sha256"]:
        raise ValueError("Hold reference checksum mismatch")
    evidence["hold_references"] = {"path": str(hold_path), "sha256": hold_meta["sha256"]}
    arc = checked("arc", arc_path)
    if (arc["training_ready"] is not False or arc["candidate_manifest_sha256"] != source_hash
            or arc["counts"]["records"] != source["counts"]["kept_rows"] or arc["counts"]["matching_fields"] != 0):
        raise ValueError("Incompatible benchmark evidence")
    by_name = {item["name"]: item for item in shards}
    direct = set()
    with hold_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            path, number = Path(row["candidate_file"]), row["record_number"]
            if (path.parent != source_path.parent or path.name not in by_name or type(number) is not int
                    or not 1 <= number <= by_name[path.name]["rows"] or not row["reasons"]):
                raise ValueError("Invalid direct hold")
            position = by_name[path.name]["offset"] + number - 1
            if position in direct:
                raise ValueError("Duplicate direct hold")
            direct.add(position)
    if len(direct) != hold_manifest["counts"]["held_records"]:
        raise ValueError("Direct hold count mismatch")
    return source, shards, grouping, evidence, direct


def held_positions(group_path, total, direct, expected_members):
    held = bytearray(total)
    for position in direct:
        held[position] = 1
    roots, previous, count = set(), -1, 0
    for batch in pq.ParquetFile(group_path).iter_batches(batch_size=65536, columns=["position", "root"]):
        for row in batch.to_pylist():
            position, root = row["position"], row["root"]
            if type(position) is not int or type(root) is not int or not previous < position < total or not 0 <= root <= position:
                raise ValueError("Invalid content-group member")
            if position in direct:
                roots.add(root)
            previous = position
            count += 1
    if count != expected_members:
        raise ValueError("Content-group member count mismatch")
    for batch in pq.ParquetFile(group_path).iter_batches(batch_size=65536, columns=["position", "root"]):
        for row in batch.to_pylist():
            if row["root"] in roots:
                held[row["position"]] = 1
    return held, len(roots)


def verify_evidence(evidence):
    for item in evidence.values():
        if sha256_file(Path(item["path"])) != item["sha256"]:
            raise ValueError(f"Evidence changed: {item['path']}")


def write_shard(source_path, stage, item, held):
    source = source_path.parent / item["name"]
    target = stage / item["name"]
    assignment_name = item["name"] + ".assignments.parquet"
    assignments = bytearray()
    with source.open("rb") as reader, target.open("xb") as writer:
        for line in reader:
            position = item["offset"] + len(assignments)
            if position >= item["offset"] + item["rows"]:
                raise ValueError("Unexpected candidate rows")
            is_held = bool(held[position])
            assignments.append(CODES["held_for_review"] if is_held else CODES["testing_train"])
            if not is_held:
                writer.write(line)
    if len(assignments) != item["rows"] or sha256_file(source) != item["sha256"]:
        raise ValueError(f"Candidate changed: {source}")
    pq.write_table(pa.table({"assignment": pa.array(assignments, type=pa.uint8())}),
                   stage / assignment_name, compression="zstd")
    return {
        "input": item["name"], "input_sha256": item["sha256"], "input_rows": item["rows"],
        "train_file": item["name"], "train_sha256": sha256_file(target),
        "train_rows": assignments.count(CODES["testing_train"]),
        "held_rows": assignments.count(CODES["held_for_review"]),
        "assignments": assignment_name, "assignments_sha256": sha256_file(stage / assignment_name),
    }


def prepare(source, grouping, holds, arc, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    candidate, shards, group_report, evidence, direct = load_evidence(source, grouping, holds, arc)
    held, roots = held_positions(grouping / "members.parquet", candidate["counts"]["kept_rows"],
                                 direct, group_report["counts"]["members"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as temp:
        stage = Path(temp)
        outputs, counts = [], Counter()
        for index, item in enumerate(shards):
            entry = write_shard(source, stage, item, held)
            outputs.append(entry)
            counts.update({"input_rows": entry["input_rows"], "train_rows": entry["train_rows"],
                           "held_rows": entry["held_rows"]})
            if (index + 1) % 10 == 0 or index + 1 == len(shards):
                print(f"Prepared {index + 1}/{len(shards)} testing train shards", flush=True)
        if counts["input_rows"] != candidate["counts"]["kept_rows"] or counts["held_rows"] != sum(held):
            raise ValueError("Testing train counts mismatch")
        verify_evidence(evidence)
        report = {
            "status": "testing-only-train-data", "training_ready": False, "testing_use_only": True,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": "ai4bharat-indiccorpv2", "license": candidate["license"],
            "license_evidence": "https://huggingface.co/datasets/ai4bharat/IndicCorpV2/blob/2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f/README.md",
            "evidence": evidence, "codes": CODES, "counts": dict(counts),
            "direct_held_rows": len(direct), "linked_held_rows": counts["held_rows"] - len(direct),
            "held_content_components": roots, "excluded_earlier_quality_review_rows": candidate["counts"]["review_rows"],
            "outputs": outputs,
            "reference_format": "Each assignment row corresponds to the same one-based input candidate shard row; output train lines retain original candidate order.",
            "limitations": [
                "For local testing only, not a fully reviewed or production training release. No training was run.",
                "No validation or test split is created. Source documents and sites are unknown, and content links are incomplete and may over-group.",
                "Other privacy patterns, underlying source rights, benchmark matches and cross-source leakage remain unresolved.",
                "Existing review and known held-out matches plus linked content components are excluded from this output, not deleted from the source.",
                "The output may overlap other datasets; do not combine without additional source and work-level checks.",
            ],
        }
        write_json(stage / "manifest.json", report)
        stage.rename(output)
    return report


def validate(source, grouping, holds, arc, output):
    destination = output / "validation.json"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite: {destination}")
    path = output / "manifest.json"
    digest = sha256_file(path)
    report = json.loads(path.read_text(encoding="utf-8"))
    candidate, shards, group_report, evidence, direct = load_evidence(source, grouping, holds, arc)
    held, roots = held_positions(grouping / "members.parquet", candidate["counts"]["kept_rows"],
                                 direct, group_report["counts"]["members"])
    if (report["status"] != "testing-only-train-data" or report["training_ready"] is not False
            or report["testing_use_only"] is not True or report["evidence"] != evidence or report["codes"] != CODES
            or report["direct_held_rows"] != len(direct) or report["held_content_components"] != roots
            or report["excluded_earlier_quality_review_rows"] != candidate["counts"]["review_rows"]):
        raise ValueError("Testing train evidence mismatch")
    entries = {item["input"]: item for item in report["outputs"]}
    if len(entries) != len(report["outputs"]) or set(entries) != {item["name"] for item in shards}:
        raise ValueError("Testing train shard coverage mismatch")
    counts = Counter({"input_rows": 0, "train_rows": 0, "held_rows": 0})
    for index, item in enumerate(shards):
        entry = entries[item["name"]]
        if (entry["input_sha256"] != item["sha256"] or entry["input_rows"] != item["rows"]
                or entry["train_file"] != item["name"]
                or entry["assignments"] != item["name"] + ".assignments.parquet"):
            raise ValueError("Testing train shard metadata mismatch")
        target, assignment_path = output / entry["train_file"], output / entry["assignments"]
        if sha256_file(target) != entry["train_sha256"] or sha256_file(assignment_path) != entry["assignments_sha256"]:
            raise ValueError("Testing train output checksum mismatch")
        observed = pq.read_table(assignment_path, columns=["assignment"]).column("assignment").to_pylist()
        with (source.parent / item["name"]).open("rb") as reader, target.open("rb") as train:
            number, train_count = 0, 0
            for number, line in enumerate(reader, 1):
                position = item["offset"] + number - 1
                if number > item["rows"]:
                    raise ValueError("Too many candidate rows")
                code = CODES["held_for_review"] if held[position] else CODES["testing_train"]
                if number > len(observed) or observed[number - 1] != code:
                    raise ValueError("Testing train assignment mismatch")
                if code == CODES["testing_train"]:
                    if train.readline() != line:
                        raise ValueError("Testing train content mismatch")
                    train_count += 1
            if number != item["rows"] or len(observed) != number or train.read(1):
                raise ValueError("Testing train row count mismatch")
        if (train_count != entry["train_rows"] or number - train_count != entry["held_rows"]
                or sha256_file(source.parent / item["name"]) != item["sha256"]
                or sha256_file(target) != entry["train_sha256"]
                or sha256_file(assignment_path) != entry["assignments_sha256"]):
            raise ValueError("Testing train count or checksum mismatch")
        counts.update({"input_rows": number, "train_rows": train_count, "held_rows": number - train_count})
        if (index + 1) % 10 == 0 or index + 1 == len(shards):
            print(f"Validated {index + 1}/{len(shards)} testing train shards", flush=True)
    if dict(counts) != report["counts"] or report["linked_held_rows"] != counts["held_rows"] - len(direct):
        raise ValueError("Testing train totals mismatch")
    verify_evidence(evidence)
    if sha256_file(path) != digest:
        raise ValueError("Testing train manifest changed")
    result = {
        "status": "verified-testing-only-train-data", "training_ready": False, "testing_use_only": True,
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "manifest_sha256": digest,
        "counts": dict(counts), "direct_held_rows": len(direct), "linked_held_rows": counts["held_rows"] - len(direct),
        "limitations": ["Verifies filtering and byte-for-byte output only; does not establish comprehensive privacy, source rights or leakage safety.",
                        "No validation or test data is created."],
    }
    write_json(destination, result)
    return result


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2 or sys.argv[1] not in ("prepare", "validate"):
        raise SystemExit("Usage: python prepare_indiccorp_testing_train.py <prepare|validate>")
    function = prepare if sys.argv[1] == "prepare" else validate
    print(json.dumps(function(SOURCE, GROUPING, HOLDS, ARC, OUTPUT)["counts"]))
