"""Create provisional book/item-level split references for ebook candidates."""

import itertools
import json
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from audit_ebook_split_feasibility import SOURCES, inspect
from prepare_indiccorpv2_candidate import sha256_file, write_json
from propose_ocr_split_references import assign_groups


ROOT = Path(r"E:\TeluguLLM")
OUTPUT = ROOT / "04_splits" / "review-only" / "ebook-proposal-2026-12-31"
FEASIBILITY = ROOT / "04_splits" / "review-only" / "ebook-split-feasibility-2026-12-31" / "manifest.json"
CODES = {"proposed_train": 0, "proposed_validation": 1, "proposed_test": 2, "held_for_review": 3}


def small_partition(groups):
    ordered = sorted(groups)
    if not 3 <= len(ordered) <= 10:
        raise ValueError("Small partition requires three to ten groups")
    total = sum(groups.values())
    if not total:
        raise ValueError("No eligible ebook records")
    best = None
    for parts in itertools.product(range(3), repeat=len(ordered)):
        if len(set(parts)) != 3:
            continue
        counts = [0, 0, 0]
        for group, part in zip(ordered, parts):
            counts[part] += groups[group]
        error = max(abs(count / total - target) for count, target in zip(counts, (0.9, 0.05, 0.05)))
        candidate = (error, parts)
        if best is None or candidate < best:
            best = candidate
    if best is None:
        raise ValueError("No three-way partition")
    return dict(zip(ordered, best[1]))


def load_collection(workspace, name, directory, group_key, expected):
    source_path = workspace / "03_clean" / directory / "manifest.json"
    holds_dir = workspace / "manifests" / "candidate-review-holds-2026-12-31" / name
    details = inspect(source_path, holds_dir, group_key)
    if details != expected:
        raise ValueError(f"Ebook feasibility evidence changed: {name}")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    holds_path = holds_dir / "manifest.json"
    holds = json.loads(holds_path.read_text(encoding="utf-8"))
    evidence = {
        "candidate_manifest": {"path": str(source_path), "sha256": sha256_file(source_path)},
        "hold_manifest": {"path": str(holds_path), "sha256": sha256_file(holds_path)},
    }

    def checked(label, path, digest):
        if sha256_file(path) != digest:
            raise ValueError(f"Ebook evidence changed: {path}")
        evidence[label] = {"path": str(path), "sha256": digest}

    review_path = holds_dir / holds["review"]["file"]
    checked("hold_references", review_path, holds["review"]["sha256"])
    for label, item in holds["audit_reports"].items():
        checked(label + "_report", Path(item["manifest"]), item["sha256"])
        checked(label + "_findings", Path(item["findings"]), item["findings_sha256"])
    arc_path = workspace / "manifests" / "arc-exact-overlap-2026-12-31" / (name + ".json")
    arc = json.loads(arc_path.read_text(encoding="utf-8"))
    if (arc["training_ready"] is not False or arc["candidate_manifest_sha256"] != evidence["candidate_manifest"]["sha256"]
            or arc["counts"]["records"] != details["candidate_records"] or arc["counts"]["matching_fields"] != 0):
        raise ValueError(f"Incompatible ebook ARC evidence: {name}")
    evidence["arc"] = {"path": str(arc_path), "sha256": sha256_file(arc_path)}
    held = set()
    with review_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            held.add((Path(row["candidate_file"]).name, row["record_number"]))
    datasets, group_sizes = {}, Counter()
    for filename in ("passages.jsonl", "review.jsonl"):
        path = source_path.parent / filename
        checked(filename, path, source["outputs"][filename]["sha256"])
        rows = []
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                row = json.loads(line)
                group = row[group_key]
                is_held = filename == "review.jsonl" or (filename, number) in held or bool(row["quality_flags"])
                rows.append((group, is_held))
                if not is_held:
                    group_sizes[group] += 1
        datasets[filename] = rows
    if (sum(map(len, datasets.values())) != details["candidate_records"]
            or sum(group_sizes.values()) != details["unheld_records"]
            or sorted(group_sizes.values(), reverse=True) != details["unheld_group_sizes_descending"]):
        raise ValueError(f"Ebook group counts changed: {name}")
    return evidence, datasets, group_sizes


def codes_for(datasets, group_codes):
    return {name: bytearray(CODES["held_for_review"] if held else group_codes[group] for group, held in rows)
            for name, rows in datasets.items()}


def verify_evidence(evidence):
    for item in evidence.values():
        if sha256_file(Path(item["path"])) != item["sha256"]:
            raise ValueError(f"Ebook input changed: {item['path']}")


def counts_for(codes):
    return {name: sum(values.count(code) for values in codes.values()) for name, code in CODES.items()}


def load_all(workspace, feasibility):
    digest = sha256_file(feasibility)
    report = json.loads(feasibility.read_text(encoding="utf-8"))
    if report["status"] != "review-only-feasibility" or report["training_ready"] is not False:
        raise ValueError("Invalid ebook feasibility report")
    all_data = {}
    for name, (directory, field) in SOURCES.items():
        evidence, datasets, groups = load_collection(workspace, name, directory, field, report["sources"][name])
        evidence["feasibility"] = {"path": str(feasibility), "sha256": digest}
        group_codes = small_partition(groups) if name == "gutenberg" else assign_groups(groups, set())
        all_data[name] = (evidence, codes_for(datasets, group_codes), len(groups))
        verify_evidence(evidence)
    return all_data


def propose(workspace, feasibility, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    data = load_all(workspace, feasibility)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as temp:
        stage = Path(temp)
        sources = {}
        for source, (evidence, datasets, group_count) in data.items():
            outputs = {}
            for filename, codes in datasets.items():
                name = source + "-" + filename + ".assignments.parquet"
                pq.write_table(pa.table({"assignment": pa.array(codes, type=pa.uint8())}), stage / name, compression="zstd")
                outputs[filename] = {"file": name, "sha256": sha256_file(stage / name),
                                     "input": evidence[filename], "rows": len(codes)}
            verify_evidence(evidence)
            sources[source] = {"evidence": evidence, "outputs": outputs, "counts": counts_for(datasets),
                               "eligible_book_or_item_groups": group_count}
        report = {
            "status": "proposed-reference-assignments-only", "training_ready": False,
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "codes": CODES, "sources": sources,
            "reference_format": "Each assignment row corresponds to the same one-based JSONL row in its named input.",
            "method": "Keep eligible rows with the same recorded book/item identifier together within each collection; retain direct quality, privacy and held-out-match holds. For Gutenberg, minimize the largest 90/5/5 deviation over all three-way group assignments. For other collections, greedily minimize squared deviation in descending group-size order.",
            "limitations": [
                "Provisional references only; no text is copied or approved for training.",
                "Gutenberg cannot approach 90/5/5 while preserving its six book groups; the user authorized choosing the best approach after being shown the imbalance.",
                "Grouping is within each collection only. Different identifiers, editions and sources may describe the same work and may cross these provisional boundaries.",
                "Source rights, attribution, privacy, text quality, related works, near-duplicates and cross-source leakage remain unresolved.",
            ],
        }
        write_json(stage / "manifest.json", report)
        stage.rename(output)
    return report


def validate(workspace, feasibility, output):
    destination = output / "validation.json"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite: {destination}")
    path = output / "manifest.json"
    digest = sha256_file(path)
    report = json.loads(path.read_text(encoding="utf-8"))
    data = load_all(workspace, feasibility)
    if (report["status"] != "proposed-reference-assignments-only" or report["training_ready"] is not False
            or report["codes"] != CODES or set(report["sources"]) != set(data)):
        raise ValueError("Ebook proposal mismatch")
    results = {}
    for source, (evidence, datasets, group_count) in data.items():
        item = report["sources"][source]
        if (item["evidence"] != evidence or item["eligible_book_or_item_groups"] != group_count
                or item["counts"] != counts_for(datasets) or set(item["outputs"]) != set(datasets)):
            raise ValueError("Ebook source evidence mismatch")
        for filename, expected in datasets.items():
            meta = item["outputs"][filename]
            name = meta["file"]
            file = output / name
            if (Path(name).name != name or meta["input"] != evidence[filename] or meta["rows"] != len(expected)
                    or sha256_file(file) != meta["sha256"]):
                raise ValueError("Ebook assignment metadata mismatch")
            observed = pq.read_table(file, columns=["assignment"]).column("assignment").to_pylist()
            if observed != list(expected) or sha256_file(file) != meta["sha256"]:
                raise ValueError("Ebook assignment mismatch")
        counts = counts_for(datasets)
        total = sum(counts[name] for name in ("proposed_train", "proposed_validation", "proposed_test"))
        ratios = {name: counts[name] / total for name in ("proposed_train", "proposed_validation", "proposed_test")}
        if source != "gutenberg" and any(abs(ratios[name] - target) > 0.005 for name, target in (
                ("proposed_train", 0.9), ("proposed_validation", 0.05), ("proposed_test", 0.05))):
            raise ValueError("Ebook split ratios exceed 0.5 percentage point tolerance")
        results[source] = {"counts": counts, "ratios": ratios, "eligible_book_or_item_groups": group_count}
        verify_evidence(evidence)
    if sha256_file(path) != digest:
        raise ValueError("Ebook proposal changed")
    result = {
        "status": "verified-provisional-assignments-only", "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "proposal_manifest_sha256": digest,
        "sources": results,
        "limitations": ["Verifies recorded item boundaries within each source only, not cross-source works, rights, privacy or leakage.",
                        "Gutenberg necessarily has an uneven three-way split."],
    }
    write_json(destination, result)
    return result


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2 or sys.argv[1] not in ("propose", "validate"):
        raise SystemExit("Usage: python propose_ebook_split_references.py <propose|validate>")
    function = propose if sys.argv[1] == "propose" else validate
    print(json.dumps(function(ROOT, FEASIBILITY, OUTPUT)))
