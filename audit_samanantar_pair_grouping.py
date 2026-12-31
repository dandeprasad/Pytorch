"""Identify repeated complete translation pairs without copying their content."""

import hashlib
import json
import sqlite3
import tempfile
import unicodedata
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from prepare_indiccorpv2_candidate import sha256_file, write_json


ROOT = Path(r"E:\TeluguLLM")
SOURCE = ROOT / "03_clean" / "samanantar-parallel-candidate-v1" / "manifest.json"
OUTPUT = ROOT / "manifests" / "samanantar-exact-pair-groups-2026-12-31"


def pair_digest(source, target):
    normalized = [" ".join(unicodedata.normalize("NFC", value).split()).casefold()
                  for value in (source, target)]
    if not all(normalized):
        return None
    data = json.dumps(normalized, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).digest()


def scan_shard(path, meta, shard_number, db):
    digest = hashlib.sha256()
    counts = Counter({"records": 0, "indexed_pairs": 0, "empty_side": 0})
    batch = []
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            digest.update(line)
            row = json.loads(line)
            if not isinstance(row["source"], str) or not isinstance(row["target"], str):
                raise ValueError(f"Non-string translation field: {path}:{number}")
            pair = pair_digest(row["source"], row["target"])
            counts["records"] += 1
            if pair is None:
                counts["empty_side"] += 1
            else:
                batch.append((pair, shard_number, number))
                counts["indexed_pairs"] += 1
            if len(batch) >= 5000:
                db.executemany("INSERT INTO pairs VALUES (?, ?, ?)", batch)
                batch.clear()
        db.executemany("INSERT INTO pairs VALUES (?, ?, ?)", batch)
    if (digest.hexdigest() != meta["output_sha256"] or sha256_file(path) != meta["output_sha256"]
            or counts["records"] != meta["records"]):
        raise ValueError(f"Shard checksum, stability or count mismatch: {path}")
    return counts


def audit(source_manifest, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    manifest_hash = sha256_file(source_manifest)
    source = json.loads(source_manifest.read_text(encoding="utf-8"))
    if source["source_id"] != "ai4bharat-samanantar" or source["training_ready"] is not False:
        raise ValueError("Unexpected Samanantar candidate status")
    shards = source["shards"]
    names = [item["output"] for item in shards]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate candidate shard")
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    totals = Counter({"groups": 0, "records_in_groups": 0})
    with tempfile.TemporaryDirectory(prefix="samanantar-pair-index-", dir=output.parent) as temp:
        with closing(sqlite3.connect(str(Path(temp) / "index.sqlite"))) as db:
            db.execute("CREATE TABLE pairs (digest BLOB NOT NULL, shard INTEGER NOT NULL, line INTEGER NOT NULL)")
            for index, meta in enumerate(shards):
                totals.update(scan_shard(source_manifest.parent / meta["output"], meta, index, db))
                print(f"pairs: {index + 1}/{len(shards)} shards, {totals['records']:,} records", flush=True)
            if totals["records"] != source["counts"]["records"]:
                raise ValueError("Candidate total count mismatch")
            db.execute("CREATE INDEX pairs_digest ON pairs(digest)")
            with (stage / "groups.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
                for (digest,) in db.execute("SELECT digest FROM pairs GROUP BY digest HAVING COUNT(*) > 1"):
                    refs = [{"shard": names[shard], "line": line}
                            for shard, line in db.execute(
                                "SELECT shard, line FROM pairs WHERE digest = ? ORDER BY shard, line", (digest,)
                            )]
                    totals["groups"] += 1
                    totals["records_in_groups"] += len(refs)
                    stream.write(json.dumps({"records": refs}) + "\n")
    if sha256_file(source_manifest) != manifest_hash:
        raise ValueError("Candidate manifest changed")
    for meta in shards:
        if sha256_file(source_manifest.parent / meta["output"]) != meta["output_sha256"]:
            raise ValueError(f"Candidate shard changed: {meta['output']}")
    report = {
        "status": "review-only", "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_manifest": str(source_manifest), "candidate_manifest_sha256": manifest_hash,
        "counts": dict(totals),
        "groups": {"file": "groups.jsonl", "sha256": sha256_file(stage / "groups.jsonl")},
        "method": "Group equal SHA-256 of both NFC, whitespace-collapsed, case-folded fields together.",
        "limitations": [
            "Only complete pair equality is checked; shared source or target alone, near-duplicates and translations are not detected.",
            "Pairs with an empty side are excluded; equal pairs are review candidates, not confirmed source-work identities.",
            "No document/site provenance, cross-source leakage or official split boundaries are established.",
            "Only references are recorded. No rows are removed, split or approved for training.",
        ],
    }
    write_json(stage / "manifest.json", report)
    stage.rename(output)
    return report


if __name__ == "__main__":
    print(json.dumps(audit(SOURCE, OUTPUT)["counts"]))
