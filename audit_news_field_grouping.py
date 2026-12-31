"""Find repeated normalized news fields across rows, retaining references only."""

import csv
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


WORKSPACE = Path(r"E:\TeluguLLM")
PRIOR = WORKSPACE / "manifests" / "structured-csv-quality-audit-2026-12-31" / "manifest.json"
OUTPUT = WORKSPACE / "manifests" / "news-field-grouping-2026-12-31"
SOURCE = "surya-telugu-news"
FIELDS = ("inputs", "targets")
MIN_LENGTH = 40


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


def scan(source, expected_hash, expected_rows, connection):
    if sha256_file(source) != expected_hash:
        raise ValueError(f"Source checksum mismatch: {source}")
    counts = Counter({"records": 0, "fields_indexed": 0, "short_or_empty_fields": 0})
    connection.execute("CREATE TABLE fields (digest BLOB NOT NULL, row_no INTEGER NOT NULL, field_no INTEGER NOT NULL)")
    csv.field_size_limit(16 * 1024 * 1024)
    batch = []
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("Missing or duplicate CSV headers")
        if not set(FIELDS).issubset(reader.fieldnames):
            raise ValueError("Missing news fields")
        for number, row in enumerate(reader, 1):
            if None in row:
                raise ValueError(f"Extra CSV fields at data row {number}")
            counts["records"] += 1
            for index, field in enumerate(FIELDS):
                text = normalize(row[field] or "")
                if len(text) < MIN_LENGTH:
                    counts["short_or_empty_fields"] += 1
                    continue
                digest = hashlib.sha256(text.encode("utf-8")).digest()
                batch.append((digest, number, index))
                counts["fields_indexed"] += 1
            if len(batch) >= 5000:
                connection.executemany("INSERT INTO fields VALUES (?, ?, ?)", batch)
                batch.clear()
        connection.executemany("INSERT INTO fields VALUES (?, ?, ?)", batch)
    if counts["records"] != expected_rows or sha256_file(source) != expected_hash:
        raise ValueError("Source count mismatch or file changed")
    connection.execute("CREATE INDEX fields_digest ON fields(digest)")
    return counts


def audit(prior_path, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    prior_hash = sha256_file(prior_path)
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    if prior["status"] != "review-only" or prior["training_ready"] is not False:
        raise ValueError("Unexpected structured audit status")
    meta = prior["sources"][SOURCE]
    source = Path(meta["input"])
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    with tempfile.TemporaryDirectory(prefix="news-grouping-") as temp:
        with closing(sqlite3.connect(str(Path(temp) / "index.sqlite"))) as db:
            counts = scan(source, meta["input_sha256"], meta["counts"]["records"], db)
            counts.update({"groups": 0, "cross_field_groups": 0})
            affected = set()
            query = "SELECT digest FROM fields GROUP BY digest HAVING MIN(row_no) <> MAX(row_no)"
            with (stage / "groups.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
                for (digest,) in db.execute(query):
                    members = [{"data_row": row_no, "field": FIELDS[field_no]}
                               for row_no, field_no in db.execute(
                                   "SELECT row_no, field_no FROM fields WHERE digest = ? ORDER BY row_no, field_no",
                                   (digest,),
                               )]
                    affected.update(member["data_row"] for member in members)
                    counts["groups"] += 1
                    counts["cross_field_groups"] += len({member["field"] for member in members}) > 1
                    stream.write(json.dumps({"records": members}) + "\n")
            counts["distinct_rows_in_groups"] = len(affected)
    if sha256_file(prior_path) != prior_hash or sha256_file(source) != meta["input_sha256"]:
        raise ValueError("Input changed during audit")
    report = {
        "status": "review-only",
        "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_id": SOURCE,
        "source": str(source),
        "source_sha256": meta["input_sha256"],
        "prior_audit": str(prior_path),
        "prior_audit_sha256": prior_hash,
        "fields": list(FIELDS),
        "method": "NFC, whitespace collapse and casefold; group equal SHA-256 of fields with at least 40 code points across different CSV rows",
        "counts": dict(counts),
        "groups": {"file": "groups.jsonl", "sha256": sha256_file(stage / "groups.jsonl")},
        "limitations": [
            "Field matches are possible relationships, not confirmed duplicate articles or permissions.",
            "Different wordings, shorter fields, translations, substrings and other sources are not compared.",
            "Groups are not split assignments and do not establish privacy or training readiness.",
            "Only row and field references are retained; source text remains unchanged.",
        ],
    }
    write_json(stage / "manifest.json", report)
    stage.rename(output)
    return report


if __name__ == "__main__":
    print(json.dumps(audit(PRIOR, OUTPUT)["counts"]))
