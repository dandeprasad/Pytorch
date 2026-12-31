"""Independently verify Sangraha grouping references and component closure."""

import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

from prepare_indiccorpv2_candidate import sha256_file, write_json


ROOT = Path(r"E:\TeluguLLM\manifests\sangraha-grouping-review-2026-12-31")


def validate(directory):
    output = directory / "validation.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    report_path = directory / "manifest.json"
    report_hash = sha256_file(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["status"] != "review-only" or report["training_ready"] is not False:
        raise ValueError("Unexpected grouping report status")
    candidate_path = Path(report["candidate_manifest"])
    if sha256_file(candidate_path) != report["candidate_manifest_sha256"]:
        raise ValueError("Candidate manifest checksum mismatch")
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    files = {item["output_file"]: item for item in candidate["files"]}
    if len(files) != len(candidate["files"]):
        raise ValueError("Duplicate candidate shard")
    paths = {}
    for name, info in report["outputs"].items():
        path = directory / info["file"]
        if sha256_file(path) != info["sha256"]:
            raise ValueError(f"Grouping file checksum mismatch: {path}")
        paths[name] = path

    parent = {}
    wanted = defaultdict(dict)
    baselines = {}
    counts = Counter()

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def read_refs(row):
        refs = []
        for ref in row["records"]:
            name, number = ref["shard"], ref["row"]
            if name not in files or type(number) is not int or not 1 <= number <= files[name]["output_rows"]:
                raise ValueError("Invalid group reference")
            refs.append((name, number))
        if len(refs) < 2 or len(set(refs)) != len(refs):
            raise ValueError("Invalid group size or duplicate member")
        return refs

    for kind, filename in (("document_id", "document-id-groups.jsonl"), ("text", "text-groups.jsonl")):
        seen = set()
        with paths[filename].open(encoding="utf-8") as stream:
            for index, line in enumerate(stream):
                refs = read_refs(json.loads(line))
                for ref in refs:
                    if ref in seen:
                        raise ValueError("Record occurs in multiple groups of the same kind")
                    seen.add(ref)
                    parent.setdefault(ref, ref)
                    wanted[ref[0]].setdefault(ref[1], []).append((kind, index))
                first = root(refs[0])
                for ref in refs[1:]:
                    other = root(ref)
                    if first != other:
                        parent[other] = first
                counts[f"{kind}_groups"] += 1
                counts[f"{kind}_group_references"] += len(refs)
        for suffix in ("groups", "group_references"):
            key = f"{kind}_{suffix}"
            if counts[key] != report["counts"][key]:
                raise ValueError(f"Grouping count mismatch: {key}")

    component_refs = set()
    roots_seen = set()
    with paths["components.jsonl"].open(encoding="utf-8") as stream:
        for line in stream:
            refs = read_refs(json.loads(line))
            if any(ref not in parent or ref in component_refs for ref in refs):
                raise ValueError("Unexpected or repeated component member")
            roots = {root(ref) for ref in refs}
            if len(roots) != 1 or next(iter(roots)) in roots_seen:
                raise ValueError("Components do not match transitive grouping links")
            roots_seen.update(roots)
            component_refs.update(refs)
            counts["components"] += 1
            counts["records_in_components"] += len(refs)
            counts["largest_component"] = max(counts["largest_component"], len(refs))
    if component_refs != set(parent):
        raise ValueError("Components omit grouped records")
    for key in ("components", "records_in_components", "largest_component"):
        if counts[key] != report["counts"][key]:
            raise ValueError(f"Component count mismatch: {key}")

    for name, positions in wanted.items():
        path = candidate_path.parent / name
        meta = files[name]
        if sha256_file(path) != meta["output_sha256"]:
            raise ValueError(f"Candidate checksum mismatch: {path}")
        found = set()
        row_number = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=["doc_id", "text"]):
            for row in batch.to_pylist():
                row_number += 1
                if row_number not in positions:
                    continue
                found.add(row_number)
                for kind, group in positions[row_number]:
                    value = row["doc_id"] if kind == "document_id" else " ".join(
                        unicodedata.normalize("NFC", row["text"]).split()).casefold()
                    digest = hashlib.sha512(value.encode("utf-8")).digest()
                    key = (kind, group)
                    if key in baselines and baselines[key] != digest:
                        raise ValueError(f"Group members do not match: {kind}, group {group}")
                    baselines[key] = digest
        if found != set(positions) or row_number != meta["output_rows"] or sha256_file(path) != meta["output_sha256"]:
            raise ValueError(f"Candidate count, reference or stability mismatch: {path}")
        print(f"validated: {name}, {len(found):,} grouped positions", flush=True)

    if sha256_file(report_path) != report_hash or sha256_file(candidate_path) != report["candidate_manifest_sha256"]:
        raise ValueError("Input manifest changed during validation")
    for name, path in paths.items():
        if sha256_file(path) != report["outputs"][name]["sha256"]:
            raise ValueError("Grouping file changed during validation")
    result = {
        "status": "verified-review-constraints-only", "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "grouping_manifest_sha256": report_hash, "counts": dict(counts),
        "referenced_shards_checked": len(wanted),
        "method": "Recheck each reported reference using SHA-512 and independently reconstruct transitive components.",
        "limitations": [
            "Does not independently rescan unreported records for missing groups.",
            "Hash equality is a practical proxy; neither related works nor near-duplicates are established.",
            "No actual split assignment or training-readiness approval is validated.",
        ],
    }
    write_json(output, result)
    return result


if __name__ == "__main__":
    print(json.dumps(validate(ROOT)["counts"]))
