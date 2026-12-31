"""Merge complete-pair and individual-side links into review components."""

import bisect
import json
import sqlite3
import tempfile
from array import array
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from prepare_indiccorpv2_candidate import sha256_file, write_json


ROOT = Path(r"E:\TeluguLLM")
SOURCE = ROOT / "03_clean" / "samanantar-parallel-candidate-v1" / "manifest.json"
INPUTS = {
    "pairs": ROOT / "manifests" / "samanantar-exact-pair-groups-2026-12-31",
    "sides": ROOT / "manifests" / "samanantar-exact-side-groups-2026-12-31",
}
OUTPUT = ROOT / "manifests" / "samanantar-review-components-2026-12-31"


class Components:
    def __init__(self, total):
        self.parent = array("i", [-1]) * total

    def root(self, index):
        if self.parent[index] == -1:
            self.parent[index] = index
        while self.parent[index] != index:
            self.parent[index] = self.parent[self.parent[index]]
            index = self.parent[index]
        return index

    def link(self, first, second):
        a, b = self.root(first), self.root(second)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def build(source_manifest, inputs, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    source_hash = sha256_file(source_manifest)
    source = json.loads(source_manifest.read_text(encoding="utf-8"))
    if source["source_id"] != "ai4bharat-samanantar" or source["training_ready"] is not False:
        raise ValueError("Unexpected candidate status")
    offsets, shard_index, total = [], {}, 0
    for meta in source["shards"]:
        if meta["output"] in shard_index or meta["records"] < 1:
            raise ValueError("Duplicate or empty candidate shard")
        shard_index[meta["output"]] = len(offsets)
        offsets.append(total)
        total += meta["records"]
    if total != source["counts"]["records"]:
        raise ValueError("Candidate count mismatch")
    components = Components(total)
    audit_refs = {}
    for kind in ("pairs", "sides"):
        directory = inputs[kind]
        path = directory / "manifest.json"
        report_hash = sha256_file(path)
        report = json.loads(path.read_text(encoding="utf-8"))
        if (report["status"] != "review-only" or report["training_ready"] is not False
                or report["candidate_manifest_sha256"] != source_hash):
            raise ValueError(f"Incompatible grouping report: {kind}")
        group_path = directory / report["groups"]["file"]
        if sha256_file(group_path) != report["groups"]["sha256"]:
            raise ValueError(f"Grouping checksum mismatch: {kind}")
        counts = Counter()
        with group_path.open(encoding="utf-8") as stream:
            for line in stream:
                group = json.loads(line)
                refs = group["records"]
                if len(refs) < 2:
                    raise ValueError("Group needs at least two records")
                if kind == "sides" and group["side"] not in ("source", "target"):
                    raise ValueError("Unknown group side")
                seen = set()
                for ref in refs:
                    i = shard_index[ref["shard"]]
                    number = ref["line"]
                    if type(number) is not int or not 1 <= number <= source["shards"][i]["records"]:
                        raise ValueError("Invalid group reference")
                    position = offsets[i] + number - 1
                    if position in seen:
                        raise ValueError("Duplicate reference within group")
                    seen.add(position)
                first = min(seen)
                for position in seen:
                    if position != first:
                        components.link(first, position)
                counts["groups"] += 1
                counts["references"] += len(refs)
        if kind == "pairs":
            expected = (report["counts"]["groups"], report["counts"]["records_in_groups"])
        else:
            expected = (report["counts"]["source_groups"] + report["counts"]["target_groups"],
                        report["counts"]["source_group_references"] + report["counts"]["target_group_references"])
        if (counts["groups"], counts["references"]) != expected:
            raise ValueError(f"Grouping count mismatch: {kind}")
        if sha256_file(path) != report_hash or sha256_file(group_path) != report["groups"]["sha256"]:
            raise ValueError(f"Grouping inputs changed: {kind}")
        audit_refs[kind] = {"manifest": str(path), "sha256": report_hash,
                            "groups": str(group_path), "groups_sha256": report["groups"]["sha256"]}
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    counts = Counter({"components": 0, "records_in_components": 0, "largest_component": 0})
    with tempfile.TemporaryDirectory(prefix="samanantar-components-index-", dir=output.parent) as temp:
        with closing(sqlite3.connect(str(Path(temp) / "index.sqlite"))) as db:
            db.execute("CREATE TABLE members (root INTEGER NOT NULL, position INTEGER NOT NULL)")
            batch = []
            for position, parent in enumerate(components.parent):
                if parent != -1:
                    batch.append((components.root(position), position))
                    if len(batch) >= 5000:
                        db.executemany("INSERT INTO members VALUES (?, ?)", batch)
                        batch.clear()
            db.executemany("INSERT INTO members VALUES (?, ?)", batch)
            db.execute("CREATE INDEX members_root ON members(root)")
            with (stage / "components.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
                for (root,) in db.execute("SELECT root FROM members GROUP BY root"):
                    records = []
                    for (position,) in db.execute("SELECT position FROM members WHERE root = ? ORDER BY position", (root,)):
                        i = bisect.bisect_right(offsets, position) - 1
                        records.append({"shard": source["shards"][i]["output"], "line": position - offsets[i] + 1})
                    if len(records) < 2:
                        raise ValueError("Unexpected singleton component")
                    counts["components"] += 1
                    counts["records_in_components"] += len(records)
                    counts["largest_component"] = max(counts["largest_component"], len(records))
                    stream.write(json.dumps({"records": records}) + "\n")
    if sha256_file(source_manifest) != source_hash:
        raise ValueError("Candidate manifest changed")
    for info in audit_refs.values():
        if sha256_file(Path(info["manifest"])) != info["sha256"] or sha256_file(Path(info["groups"])) != info["groups_sha256"]:
            raise ValueError("Grouping inputs changed during consolidation")
    report = {
        "status": "review-only", "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_manifest": str(source_manifest), "candidate_manifest_sha256": source_hash,
        "inputs": audit_refs, "counts": dict(counts),
        "components": {"file": "components.jsonl", "sha256": sha256_file(stage / "components.jsonl")},
        "limitations": [
            "Components are transitive possible relationships, not confirmed duplicate works or translation errors.",
            "Common phrases can connect unrelated records; individual links and large components need review.",
            "Short individual sides, near-duplicates and other sources are not covered by the side audit.",
            "Unlisted records are not proven unique. No split or training approval is granted.",
        ],
    }
    write_json(stage / "manifest.json", report)
    stage.rename(output)
    return report


if __name__ == "__main__":
    print(json.dumps(build(SOURCE, INPUTS, OUTPUT)["counts"]))
