"""Find repeated individual translation sides across Samanantar pairs."""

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
OUTPUT = ROOT / "manifests" / "samanantar-exact-side-groups-2026-12-31"
SIDES = ("source", "target")
MIN_LENGTH = 40


def scan_shard(path, meta, shard_number, db):
    digest = hashlib.sha256()
    counts = Counter({"records": 0, "source_indexed": 0, "target_indexed": 0,
                      "source_short_or_empty": 0, "target_short_or_empty": 0})
    batch = []
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            digest.update(line)
            row = json.loads(line)
            counts["records"] += 1
            for side_number, side in enumerate(SIDES):
                if not isinstance(row[side], str):
                    raise ValueError(f"Non-string translation field: {path}:{number}")
                text = " ".join(unicodedata.normalize("NFC", row[side]).split()).casefold()
                if len(text) < MIN_LENGTH:
                    counts[f"{side}_short_or_empty"] += 1
                else:
                    batch.append((side_number, hashlib.sha256(text.encode("utf-8")).digest(), shard_number, number))
                    counts[f"{side}_indexed"] += 1
            if len(batch) >= 5000:
                db.executemany("INSERT INTO sides VALUES (?, ?, ?, ?)", batch)
                batch.clear()
        db.executemany("INSERT INTO sides VALUES (?, ?, ?, ?)", batch)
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
    totals = Counter({"source_groups": 0, "target_groups": 0,
                      "source_group_references": 0, "target_group_references": 0})
    with tempfile.TemporaryDirectory(prefix="samanantar-side-index-", dir=output.parent) as temp:
        with closing(sqlite3.connect(str(Path(temp) / "index.sqlite"))) as db:
            db.execute("CREATE TABLE sides (side INTEGER NOT NULL, digest BLOB NOT NULL, shard INTEGER NOT NULL, line INTEGER NOT NULL)")
            for index, meta in enumerate(shards):
                totals.update(scan_shard(source_manifest.parent / meta["output"], meta, index, db))
                print(f"sides: {index + 1}/{len(shards)} shards, {totals['records']:,} records", flush=True)
            if totals["records"] != source["counts"]["records"]:
                raise ValueError("Candidate total count mismatch")
            db.execute("CREATE INDEX sides_key ON sides(side, digest)")
            query = "SELECT side, digest FROM sides GROUP BY side, digest HAVING COUNT(*) > 1"
            with (stage / "groups.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
                for side_number, digest in db.execute(query):
                    refs = [{"shard": names[shard], "line": line}
                            for shard, line in db.execute(
                                "SELECT shard, line FROM sides WHERE side = ? AND digest = ? ORDER BY shard, line",
                                (side_number, digest),
                            )]
                    side = SIDES[side_number]
                    totals[f"{side}_groups"] += 1
                    totals[f"{side}_group_references"] += len(refs)
                    stream.write(json.dumps({"side": side, "records": refs}) + "\n")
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
        "method": "Group equal SHA-256 of each side separately after NFC, whitespace collapse and casefold; minimum 40 code points.",
        "limitations": [
            "Repeated sides can be generic or have different valid translations; they are possible relationships, not confirmed duplicates.",
            "Fields shorter than 40 code points, near-duplicates and other sources are not compared.",
            "Groups on each side can overlap and must be merged transitively before any split assignment.",
            "No document/site provenance or cross-source separation is established. No records are altered or approved.",
        ],
    }
    write_json(stage / "manifest.json", report)
    stage.rename(output)
    return report


if __name__ == "__main__":
    print(json.dumps(audit(SOURCE, OUTPUT)["counts"]))
