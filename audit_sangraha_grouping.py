"""Build review-only Sangraha grouping constraints from candidate records."""

import bisect
import hashlib
import json
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path

import pyarrow.parquet as pq

from audit_arc_exact_overlap import normalize
from consolidate_samanantar_groups import Components
from prepare_indiccorpv2_candidate import sha256_file, write_json


ROOT = Path(r"E:\TeluguLLM")
SOURCE = ROOT / "03_clean" / "sangraha-synthetic-full-no-unk" / "manifest.json"
OUTPUT = ROOT / "manifests" / "sangraha-grouping-review-2026-12-31"


def scan_shard(path, meta, offset, db):
    if sha256_file(path) != meta["output_sha256"]:
        raise ValueError(f"Candidate checksum mismatch: {path}")
    count = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=["doc_id", "text"]):
        rows = []
        for row in batch.to_pylist():
            doc_id, text = row["doc_id"], row["text"]
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError(f"Invalid document ID: {path}:{count + 1}")
            normalized = normalize(text)
            if not normalized:
                raise ValueError(f"Empty normalized text: {path}:{count + 1}")
            rows.append((offset + count, hashlib.sha256(doc_id.encode("utf-8")).digest(),
                         hashlib.sha256(normalized.encode("utf-8")).digest()))
            count += 1
        db.executemany("INSERT INTO records VALUES (?, ?, ?)", rows)
    if count != meta["output_rows"] or sha256_file(path) != meta["output_sha256"]:
        raise ValueError(f"Candidate row count or checksum changed: {path}")
    return count


def reference(position, offsets, files):
    index = bisect.bisect_right(offsets, position) - 1
    return {"shard": files[index]["output_file"], "row": position - offsets[index] + 1}


def write_groups(db, column, kind, output, components, offsets, files, counts):
    db.execute(f"CREATE INDEX records_{column} ON records({column}, position)")
    query = f"SELECT {column}, position FROM records WHERE {column} IN " \
            f"(SELECT {column} FROM records GROUP BY {column} HAVING COUNT(*) > 1) " \
            f"ORDER BY {column}, position"
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        for _, group in groupby(db.execute(query), key=lambda row: row[0]):
            positions = [position for _, position in group]
            if len(positions) < 2:
                raise ValueError("Unexpected singleton group")
            for position in positions[1:]:
                components.link(positions[0], position)
            counts[f"{kind}_groups"] += 1
            counts[f"{kind}_group_references"] += len(positions)
            stream.write(json.dumps({"records": [reference(p, offsets, files) for p in positions]}) + "\n")


def write_components(db, components, offsets, files, output, counts):
    db.execute("CREATE TABLE members (root INTEGER NOT NULL, position INTEGER NOT NULL)")
    batch = []
    for position, parent in enumerate(components.parent):
        if parent != -1:
            batch.append((components.root(position), position))
            if len(batch) == 5000:
                db.executemany("INSERT INTO members VALUES (?, ?)", batch)
                batch.clear()
    db.executemany("INSERT INTO members VALUES (?, ?)", batch)
    db.execute("CREATE INDEX members_root ON members(root, position)")
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        for _, group in groupby(db.execute("SELECT root, position FROM members ORDER BY root, position"),
                                key=lambda row: row[0]):
            positions = [position for _, position in group]
            if len(positions) < 2:
                raise ValueError("Unexpected singleton component")
            counts["components"] += 1
            counts["records_in_components"] += len(positions)
            counts["largest_component"] = max(counts["largest_component"], len(positions))
            stream.write(json.dumps({"records": [reference(p, offsets, files) for p in positions]}) + "\n")


def audit(source_manifest, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    manifest_hash = sha256_file(source_manifest)
    source = json.loads(source_manifest.read_text(encoding="utf-8"))
    if source["source_id"] != "ai4bharat-sangraha-synthetic-telugu" or source["training_ready"] is not False:
        raise ValueError("Unexpected Sangraha candidate status")
    files = source["files"]
    offsets, names, total = [], set(), 0
    for item in files:
        name, count = item["output_file"], item["output_rows"]
        if Path(name).name != name or name in names or type(count) is not int or count < 1:
            raise ValueError("Invalid or duplicate candidate shard")
        offsets.append(total)
        total += count
        names.add(name)
    if total != source["counts"]["kept_rows"]:
        raise ValueError("Candidate manifest total mismatch")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    components = Components(total)
    counts = Counter({"records": 0, "document_id_groups": 0, "document_id_group_references": 0,
                      "text_groups": 0, "text_group_references": 0, "components": 0,
                      "records_in_components": 0, "largest_component": 0})
    with tempfile.TemporaryDirectory(prefix="sangraha-group-index-", dir=output.parent) as temp:
        with closing(sqlite3.connect(str(Path(temp) / "index.sqlite"))) as db:
            db.execute("CREATE TABLE records (position INTEGER NOT NULL, id_hash BLOB NOT NULL, text_hash BLOB NOT NULL)")
            for index, item in enumerate(files):
                counts["records"] += scan_shard(source_manifest.parent / item["output_file"], item, offsets[index], db)
                db.commit()
                print(f"grouping: {index + 1}/{len(files)} shards, {counts['records']:,} records", flush=True)
            write_groups(db, "id_hash", "document_id", stage / "document-id-groups.jsonl",
                         components, offsets, files, counts)
            print(f"document-ID groups: {counts['document_id_groups']:,}", flush=True)
            write_groups(db, "text_hash", "text", stage / "text-groups.jsonl",
                         components, offsets, files, counts)
            print(f"text groups: {counts['text_groups']:,}", flush=True)
            write_components(db, components, offsets, files, stage / "components.jsonl", counts)
    if sha256_file(source_manifest) != manifest_hash:
        raise ValueError("Candidate manifest changed")
    for item in files:
        if sha256_file(source_manifest.parent / item["output_file"]) != item["output_sha256"]:
            raise ValueError(f"Candidate shard changed: {item['output_file']}")
    report = {
        "status": "review-only", "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_manifest": str(source_manifest), "candidate_manifest_sha256": manifest_hash,
        "counts": dict(counts),
        "outputs": {name: {"file": name, "sha256": sha256_file(stage / name)}
                    for name in ("document-id-groups.jsonl", "text-groups.jsonl", "components.jsonl")},
        "method": "Group matching SHA-256 of exact document IDs or NFC, whitespace-collapsed, case-folded full text; merge links transitively.",
        "reference_format": "Candidate Parquet shard and one-based row position.",
        "limitations": [
            "Same ID can refer to conflicting texts; equal IDs and text hashes are review links, not proven document identity.",
            "Hash equality is used as a practical proxy for equality; hash collisions are theoretically possible.",
            "Near-duplicates, related source works and cross-source links are not covered; unlisted records are not proven independent.",
            "No records are altered, removed, split or approved for training.",
        ],
    }
    write_json(stage / "manifest.json", report)
    stage.rename(output)
    return report


if __name__ == "__main__":
    print(json.dumps(audit(SOURCE, OUTPUT)["counts"]))
