"""Identify possible IndicCorp relationships by normalized text fragments."""

import hashlib
import itertools
import json
import sqlite3
import tempfile
import unicodedata
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from consolidate_samanantar_groups import Components
from prepare_indiccorpv2_candidate import sha256_file, write_json


ROOT = Path(r"E:\TeluguLLM")
SOURCE = ROOT / "03_clean" / "indiccorpv2-candidate-v1" / "manifest.json"
OUTPUT = ROOT / "manifests" / "indiccorpv2-content-groups-2026-12-31"
MIN_FRAGMENT_RECORD_LENGTH = 160
FRAGMENT_LENGTH = 80
EDGE_SCHEMA = pa.schema([("kind", pa.uint8()), ("left", pa.uint32()), ("right", pa.uint32())])
MEMBER_SCHEMA = pa.schema([("position", pa.uint32()), ("root", pa.uint32())])


def keys(text):
    normalized = " ".join(unicodedata.normalize("NFC", text).split()).casefold()
    if not normalized:
        raise ValueError("Empty normalized candidate record")
    fragments = [normalized]
    if len(normalized) >= MIN_FRAGMENT_RECORD_LENGTH:
        fragments.extend((normalized[:FRAGMENT_LENGTH], normalized[-FRAGMENT_LENGTH:]))
    return [hashlib.sha256(fragment.encode("utf-8")).digest() for fragment in fragments]


class TableWriter:
    def __init__(self, path, schema):
        self.writer = pq.ParquetWriter(path, schema, compression="zstd")
        self.schema = schema
        self.rows = []

    def add(self, row):
        self.rows.append(row)
        if len(self.rows) >= 50000:
            self.flush()

    def flush(self):
        if self.rows:
            self.writer.write_table(pa.Table.from_pylist(self.rows, schema=self.schema))
            self.rows.clear()

    def close(self):
        self.flush()
        self.writer.close()


def load_source(path):
    digest = sha256_file(path)
    source = json.loads(path.read_text(encoding="utf-8"))
    if source["source_id"] != "ai4bharat-indiccorpv2" or source["training_ready"] is not False:
        raise ValueError("Unexpected IndicCorp candidate")
    shards, seen, offset = [], set(), 0
    for meta in source["shards"]:
        name, count = meta["output"], meta["counts"]["kept_rows"]
        if Path(name).name != name or name in seen or type(count) is not int or count < 0:
            raise ValueError("Invalid candidate shard metadata")
        seen.add(name)
        shards.append({"name": name, "rows": count, "offset": offset, "sha256": meta["output_sha256"]})
        offset += count
    if offset != source["counts"]["kept_rows"] or offset >= 2**32:
        raise ValueError("Candidate count mismatch or unsupported size")
    validation_path = path.parent / "validation.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if (validation["status"] != "passed" or validation["training_ready"] is not False
            or validation["manifest_sha256"] != digest or validation["counts"] != source["counts"]):
        raise ValueError("Candidate validation mismatch")
    return source, digest, shards, validation_path, sha256_file(validation_path)


def build(source_path, stage, index_dir):
    source, source_hash, shards, validation_path, validation_hash = load_source(source_path)
    total = source["counts"]["kept_rows"]
    counts = Counter({"records": 0, "records_with_fragments": 0, "short_records": 0,
                      "full_text_groups": 0, "prefix_groups": 0, "suffix_groups": 0,
                      "edges": 0, "members": 0, "components": 0, "largest_component": 0})
    components = Components(total)
    with closing(sqlite3.connect(str(index_dir / "keys.sqlite"))) as db:
        db.execute("CREATE TABLE keys (kind INTEGER NOT NULL, digest BLOB NOT NULL, position INTEGER NOT NULL)")
        for index, item in enumerate(shards):
            path = source_path.parent / item["name"]
            digest = hashlib.sha256()
            rows, count = [], 0
            with path.open("rb") as stream:
                for line in stream:
                    digest.update(line)
                    fragments = keys(line.decode("utf-8"))
                    counts["records_with_fragments" if len(fragments) == 3 else "short_records"] += 1
                    rows.extend((kind, value, item["offset"] + count) for kind, value in enumerate(fragments))
                    count += 1
                    if len(rows) >= 6000:
                        db.executemany("INSERT INTO keys VALUES (?, ?, ?)", rows)
                        rows.clear()
            db.executemany("INSERT INTO keys VALUES (?, ?, ?)", rows)
            db.commit()
            if count != item["rows"] or digest.hexdigest() != item["sha256"] or sha256_file(path) != item["sha256"]:
                raise ValueError(f"Candidate shard changed: {path}")
            counts["records"] += count
            if (index + 1) % 10 == 0 or index + 1 == len(shards):
                print(f"Indexed {index + 1}/{len(shards)} shards; {counts['records']:,} records", flush=True)
        db.execute("CREATE INDEX keys_sorted ON keys(kind, digest, position)")
        print("Indexed content keys; building components", flush=True)
        edges = TableWriter(stage / "edges.parquet", EDGE_SCHEMA)
        try:
            query = "SELECT kind, digest, position FROM keys ORDER BY kind, digest, position"
            for (kind, _), group in itertools.groupby(db.execute(query), key=lambda row: (row[0], row[1])):
                first = next(group)[2]
                second = next(group, None)
                if second is None:
                    continue
                counts[("full_text_groups", "prefix_groups", "suffix_groups")[kind]] += 1
                for _, _, position in itertools.chain((second,), group):
                    components.link(first, position)
                    edges.add({"kind": kind, "left": first, "right": position})
                    counts["edges"] += 1
        finally:
            edges.close()
    sizes = Counter()
    for position, parent in enumerate(components.parent):
        if parent != -1:
            sizes[components.root(position)] += 1
    members = TableWriter(stage / "members.parquet", MEMBER_SCHEMA)
    try:
        for position, parent in enumerate(components.parent):
            if parent != -1:
                members.add({"position": position, "root": components.root(position)})
                counts["members"] += 1
    finally:
        members.close()
    counts["components"] = len(sizes)
    counts["largest_component"] = max(sizes.values(), default=0)
    if (counts["records"] != total or counts["records_with_fragments"] + counts["short_records"] != total
            or any(size < 2 for size in sizes.values())):
        raise ValueError("Content grouping counts do not reconcile")
    if sha256_file(source_path) != source_hash or sha256_file(validation_path) != validation_hash:
        raise ValueError("Candidate evidence changed")
    for item in shards:
        if sha256_file(source_path.parent / item["name"]) != item["sha256"]:
            raise ValueError(f"Candidate shard changed: {item['name']}")
    return source_hash, validation_hash, shards, dict(counts)


def audit(source, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as temp:
        stage = Path(temp)
        with tempfile.TemporaryDirectory(prefix="indiccorp-keys-", dir=output.parent) as index:
            source_hash, validation_hash, shards, counts = build(source, stage, Path(index))
        report = {
            "status": "review-only-content-groups", "training_ready": False,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "candidate_manifest": str(source), "candidate_manifest_sha256": source_hash,
            "candidate_validation": str(source.parent / "validation.json"), "candidate_validation_sha256": validation_hash,
            "shards": shards, "counts": counts,
            "outputs": {name: {"sha256": sha256_file(stage / name)} for name in ("edges.parquet", "members.parquet")},
            "method": "NFC, whitespace collapse and casefold; connect equal full-text digests for every line and equal first or last 80-code-point fragment digests for lines of at least 160 code points. Merge links transitively.",
            "reference_format": "Zero-based global position, using the ordered shard offsets in this manifest. Edges label 0=full text, 1=prefix and 2=suffix; member roots are the lowest linked position.",
            "limitations": [
                "Content links are possible relationships, not confirmed duplicates or source documents; common fragments can over-group unrelated records.",
                "The method misses paraphrases, near-duplicates without identical end fragments, and source-document relationships. Short records have full-text comparisons only.",
                "This covers retained candidate lines only, not the 33,724 separately held quality-review rows or other collections.",
                "No split, privacy, rights or training approval is implied. Other checks remain.",
            ],
        }
        write_json(stage / "manifest.json", report)
        stage.rename(output)
    return report


def validate(source, output):
    destination = output / "validation.json"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite: {destination}")
    path = output / "manifest.json"
    digest = sha256_file(path)
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["status"] != "review-only-content-groups" or report["training_ready"] is not False:
        raise ValueError("Unexpected grouping status")
    with tempfile.TemporaryDirectory(prefix="indiccorp-verify-", dir=output.parent) as temp:
        stage = Path(temp)
        index = stage / "index"
        index.mkdir()
        source_hash, validation_hash, shards, counts = build(source, stage, index)
        if (report["candidate_manifest_sha256"] != source_hash
                or report["candidate_validation_sha256"] != validation_hash
                or report["shards"] != shards or report["counts"] != counts):
            raise ValueError("Content grouping evidence mismatch")
        for name in ("edges.parquet", "members.parquet"):
            expected = report["outputs"][name]["sha256"]
            if sha256_file(output / name) != expected or sha256_file(stage / name) != expected:
                raise ValueError(f"Content grouping output mismatch: {name}")
    if sha256_file(path) != digest:
        raise ValueError("Content grouping manifest changed")
    result = {
        "status": "verified-recomputed-content-groups-only", "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "grouping_manifest_sha256": digest,
        "counts": counts,
        "limitations": ["Recomputes the same method over all candidate lines; it does not prove document boundaries, missing near-duplicates, rights or privacy safety."],
    }
    write_json(destination, result)
    return result


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2 or sys.argv[1] not in ("audit", "validate"):
        raise SystemExit("Usage: python audit_indiccorp_content_groups.py <audit|validate>")
    function = audit if sys.argv[1] == "audit" else validate
    print(json.dumps(function(SOURCE, OUTPUT)["counts"]))
