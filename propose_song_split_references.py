"""Create review-only split references for Annamayya v2 and Wikisource songs."""

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from consolidate_song_grouping import combine
from prepare_indiccorpv2_candidate import sha256_file, write_json
from propose_sangraha_splits import assignment


ROOT = Path(r"E:\TeluguLLM")
SOURCE = ROOT / "03_clean" / "ieee-annamayya-candidate-v2" / "manifest.json"
GROUPING = ROOT / "manifests" / "song-grouping-review-2026-12-31.json"
PRIVACY = ROOT / "manifests" / "privacy-indicator-audit-2026-12-31" / "manifest.json"
ARC = ROOT / "manifests" / "arc-exact-overlap-2026-12-31" / "annamayya.json"
OUTPUT = ROOT / "04_splits" / "review-only" / "song-proposal-2026-12-31"
SEED = "telugullm-song-review-2026-12-31"
CODES = {"proposed_train": 0, "proposed_validation": 1, "proposed_test": 2, "held_for_review": 3}


def load_inputs(source_path, grouping_path, privacy_path, arc_path):
    evidence = {}

    def checked(name, path, digest=None):
        actual = sha256_file(path)
        if digest is not None and actual != digest:
            raise ValueError(f"Song evidence changed: {path}")
        evidence[name] = {"path": str(path), "sha256": actual}
        return json.loads(path.read_text(encoding="utf-8"))

    source = checked("candidate_manifest", source_path)
    if source["source_id"] != "ieee-annamayya-lyrical" or source["training_ready"] is not False:
        raise ValueError("Unexpected Annamayya candidate")
    candidate_hash = evidence["candidate_manifest"]["sha256"]
    valid = checked("candidate_validation", source_path.parent / "validation.json")
    if (valid["status"] != "passed" or valid["training_ready"] is not False
            or valid["manifest_sha256"] != candidate_hash or valid["counts"] != source["counts"]):
        raise ValueError("Annamayya candidate validation mismatch")
    groups = checked("grouping", grouping_path)
    if groups["status"] != "review-only" or groups["training_ready"] is not False:
        raise ValueError("Unexpected song grouping status")
    reports = {}
    for kind in ("exact", "title", "near"):
        meta = groups["inputs"][kind]
        reports[kind] = checked(kind, Path(meta["path"]), meta["sha256"])
        if reports[kind]["status"] != "review-only" or reports[kind]["training_ready"] is not False:
            raise ValueError("Unexpected song audit status")
    quality = reports["exact"]
    privacy = checked("privacy", privacy_path)
    arc = checked("arc", arc_path)
    if (privacy["training_ready"] is not False or arc["training_ready"] is not False
            or arc["candidate_manifest_sha256"] != candidate_hash or arc["counts"]["matching_fields"] != 0
            or arc["counts"]["records"] != source["counts"]["input_rows"]):
        raise ValueError("Song privacy or benchmark evidence mismatch")
    references = {}
    for collection in ("annamayya", "wikisource"):
        meta = quality["collections"][collection]
        path, digest = Path(meta["input"]), meta["input_sha256"]
        if (sha256_file(path) != digest or reports["title"]["collections"][collection]["input_sha256"] != digest
                or reports["near"]["sources"][collection]["sha256"] != digest
                or privacy["sources"][collection]["sha256"] != digest
                or privacy["sources"][collection]["counts"]["records_with_indicators"] != 0):
            raise ValueError(f"Inconsistent song source evidence: {collection}")
        evidence[collection + "_extracted"] = {"path": str(path), "sha256": digest}
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                row = json.loads(line)
                identity = str(row["source_row_id"] if collection == "annamayya" else row["page_id"])
                references[(collection, number, identity)] = row["text_sha256"]
        if (sum(key[0] == collection for key in references) != meta["counts"]["records"]
                or privacy["sources"][collection]["counts"]["records"] != meta["counts"]["records"]):
            raise ValueError(f"Song source count mismatch: {collection}")
    combined = combine(reports["exact"], reports["title"], reports["near"], set(references))
    if (combined["groups"] != groups["groups"]
            or combined["records_in_groups"] != groups["counts"]["records_in_groups"]
            or len(combined["groups"]) != groups["counts"]["groups"]
            or combined["relationship_edge_counts"] != groups["counts"]["relationship_edges"]):
        raise ValueError("Song group reconstruction mismatch")
    held = set()
    for finding in quality["findings"]:
        ref = (finding["collection"], finding["extracted_line"], finding["source_id"])
        if ref not in references or not finding["flags"] or ref in held:
            raise ValueError("Invalid song quality finding")
        held.add(ref)
    for collection in ("annamayya", "wikisource"):
        if sum(ref[0] == collection for ref in held) != quality["collections"][collection]["counts"]["records_with_findings"]:
            raise ValueError("Song quality hold count mismatch")
    datasets, seen = {}, set()
    for filename in ("songs.jsonl", "review.jsonl"):
        path = source_path.parent / filename
        digest = source["outputs"][filename]["sha256"]
        if sha256_file(path) != digest:
            raise ValueError(f"Song candidate changed: {path}")
        evidence["annamayya_" + filename] = {"path": str(path), "sha256": digest}
        rows = []
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                ref = ("annamayya", row["extracted_line"], str(row["source_row_id"]))
                if ref in seen or references.get(ref) != row["text_sha256"]:
                    raise ValueError("Candidate-to-extraction song identity mismatch")
                seen.add(ref)
                if filename == "review.jsonl":
                    held.add(ref)
                rows.append(ref)
        count_name = "candidate_rows" if filename == "songs.jsonl" else "review_rows"
        if len(rows) != source["counts"][count_name]:
            raise ValueError("Song candidate count mismatch")
        datasets["annamayya_" + filename] = rows
    expected_annamayya = {ref for ref in references if ref[0] == "annamayya"}
    if seen != expected_annamayya:
        raise ValueError("Annamayya candidate does not cover extracted songs")
    datasets["wikisource_songs.jsonl"] = sorted((ref for ref in references if ref[0] == "wikisource"),
                                                key=lambda ref: ref[1])
    return source, evidence, datasets, groups["groups"], held


def calculate(datasets, groups, held):
    grouped, held_groups = {}, 0
    for group in groups:
        refs = [(ref["collection"], ref["extracted_line"], ref["source_id"]) for ref in group]
        if len(refs) < 2 or len(set(refs)) != len(refs) or any(ref in grouped for ref in refs):
            raise ValueError("Invalid or overlapping song groups")
        is_held = any(ref in held for ref in refs)
        held_groups += is_held
        anchor = min(refs)
        code = CODES["held_for_review"] if is_held else assignment((anchor[0], anchor[1]), SEED)
        grouped.update((ref, code) for ref in refs)
    result = {}
    for name, rows in datasets.items():
        result[name] = bytearray(grouped[ref] if ref in grouped else (
            CODES["held_for_review"] if ref in held else assignment((ref[0], ref[1]), SEED)) for ref in rows)
    return result, held_groups


def verify_evidence(evidence):
    for item in evidence.values():
        if sha256_file(Path(item["path"])) != item["sha256"]:
            raise ValueError(f"Song input changed: {item['path']}")


def summarize(codes):
    return {name: codes.count(code) for name, code in CODES.items()}


def propose(source, grouping, privacy, arc, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    candidate, evidence, datasets, groups, held = load_inputs(source, grouping, privacy, arc)
    assignments, held_groups = calculate(datasets, groups, held)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as temp:
        stage = Path(temp)
        outputs = {}
        for name, codes in assignments.items():
            filename = name + ".assignments.parquet"
            pq.write_table(pa.table({"assignment": pa.array(codes, type=pa.uint8())}), stage / filename, compression="zstd")
            evidence_key = name if name.startswith("annamayya_") else "wikisource_extracted"
            outputs[name] = {"file": filename, "sha256": sha256_file(stage / filename),
                             "input": evidence[evidence_key], "counts": summarize(codes)}
        verify_evidence(evidence)
        report = {
            "status": "proposed-reference-assignments-only", "training_ready": False,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "evidence": evidence, "seed": SEED, "codes": CODES, "outputs": outputs,
            "known_groups": len(groups), "known_groups_held": held_groups, "direct_hold_references": len(held),
            "reference_format": "Each assignment row corresponds to the same one-based JSONL row in the named evidence input. Annamayya v2 review rows remain held; Wikisource references point to extracted data, not a clean candidate.",
            "method": "Hash source identity and extracted line into 90/5/5 buckets; all linked songs share a group anchor. Hold groups containing any recorded quality finding or Annamayya v2 review row.",
            "license": candidate["dataset_license"],
            "limitations": [
                "Provisional references, not training data or permission to train; do not combine Annamayya v1 and v2.",
                "Wikisource song references are extracted source records, not a clean candidate.",
                "Known groups are possible links, not proven works; other related works and cross-source leakage can be missed.",
                "Quality, source-edition rights, attribution, privacy and held-out contamination remain unresolved.",
            ],
        }
        write_json(stage / "manifest.json", report)
        stage.rename(output)
    return report


def validate(source, grouping, privacy, arc, output):
    destination = output / "validation.json"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite: {destination}")
    manifest_path = output / "manifest.json"
    digest = sha256_file(manifest_path)
    report = json.loads(manifest_path.read_text(encoding="utf-8"))
    _, evidence, datasets, groups, held = load_inputs(source, grouping, privacy, arc)
    assignments, held_groups = calculate(datasets, groups, held)
    if (report["status"] != "proposed-reference-assignments-only" or report["training_ready"] is not False
            or report["evidence"] != evidence or report["seed"] != SEED or report["codes"] != CODES
            or report["known_groups"] != len(groups) or report["known_groups_held"] != held_groups
            or report["direct_hold_references"] != len(held) or set(report["outputs"]) != set(assignments)):
        raise ValueError("Song proposal evidence mismatch")
    counts = {}
    for name, expected in assignments.items():
        info = report["outputs"][name]
        filename = info["file"]
        path = output / filename
        evidence_key = name if name.startswith("annamayya_") else "wikisource_extracted"
        if (info["input"] != evidence[evidence_key] or Path(filename).name != filename
                or sha256_file(path) != info["sha256"]):
            raise ValueError("Song assignment checksum mismatch")
        observed = pq.read_table(path, columns=["assignment"]).column("assignment").to_pylist()
        if observed != list(expected) or info["counts"] != summarize(expected) or sha256_file(path) != info["sha256"]:
            raise ValueError("Song assignment mismatch")
        counts[name] = info["counts"]
    verify_evidence(evidence)
    if sha256_file(manifest_path) != digest:
        raise ValueError("Song proposal changed")
    result = {
        "status": "verified-provisional-assignments-only", "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "proposal_manifest_sha256": digest,
        "counts": counts, "known_groups": len(groups), "known_groups_held": held_groups,
        "limitations": ["Validates recorded groups and holds only; additional related songs, rights, privacy and leakage remain unresolved."],
    }
    write_json(destination, result)
    return result


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2 or sys.argv[1] not in ("propose", "validate"):
        raise SystemExit("Usage: python propose_song_split_references.py <propose|validate>")
    function = propose if sys.argv[1] == "propose" else validate
    print(json.dumps(function(SOURCE, GROUPING, PRIVACY, ARC, OUTPUT)))
