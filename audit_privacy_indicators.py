"""Flag limited contact-information patterns without copying matched content."""

import csv
import json
import re
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from prepare_indiccorpv2_candidate import sha256_file, write_json


WORKSPACE = Path(r"E:\TeluguLLM")
STRUCTURED_AUDIT = WORKSPACE / "manifests" / "structured-csv-quality-audit-2026-12-31" / "manifest.json"
SONG_AUDIT = WORKSPACE / "manifests" / "song-quality-audit-2026-12-31.json"
OUTPUT = WORKSPACE / "manifests" / "privacy-indicator-audit-2026-12-31"
EMAIL = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9-])")
INDIAN_MOBILE = re.compile(r"(?<![A-Za-z0-9])(?:\+91[ -]?|0)?[6-9][0-9]{4}[ -]?[0-9]{5}(?![0-9])")


def indicators(value):
    flags = []
    if EMAIL.search(value):
        flags.append("possible_email")
    if INDIAN_MOBILE.search(value):
        flags.append("possible_indian_mobile")
    return flags


def scan_csv(source_id, meta, findings):
    path = Path(meta["input"])
    if sha256_file(path) != meta["input_sha256"]:
        raise ValueError(f"CSV checksum mismatch: {path}")
    counts = Counter({"records": 0, "records_with_indicators": 0,
                      "possible_email": 0, "possible_indian_mobile": 0})
    csv.field_size_limit(16 * 1024 * 1024)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"Missing or duplicate CSV headers: {path}")
        if not set(meta["columns_checked"]).issubset(reader.fieldnames):
            raise ValueError(f"Missing CSV columns: {path}")
        for number, row in enumerate(reader, 1):
            if None in row:
                raise ValueError(f"Extra CSV fields: {path}:{number}")
            fields = {column: indicators(row[column] or "") for column in meta["columns_checked"]}
            fields = {column: flags for column, flags in fields.items() if flags}
            counts["records"] += 1
            if fields:
                flags = {flag for values in fields.values() for flag in values}
                counts["records_with_indicators"] += 1
                counts.update(flags)
                findings.write(json.dumps({"source_id": source_id, "data_row": number, "fields": fields}) + "\n")
    if counts["records"] != meta["counts"]["records"] or sha256_file(path) != meta["input_sha256"]:
        raise ValueError(f"CSV count mismatch or file changed: {path}")
    return {"input": str(path), "sha256": meta["input_sha256"],
            "columns_checked": meta["columns_checked"], "counts": dict(counts)}


def scan_songs(collection, meta, findings):
    path = Path(meta["input"])
    if sha256_file(path) != meta["input_sha256"]:
        raise ValueError(f"Song checksum mismatch: {path}")
    counts = Counter({"records": 0, "records_with_indicators": 0,
                      "possible_email": 0, "possible_indian_mobile": 0})
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            flags = indicators(row["text"])
            counts["records"] += 1
            if flags:
                counts["records_with_indicators"] += 1
                counts.update(flags)
                identity = str(row["page_id"] if collection == "wikisource" else row["source_row_id"])
                findings.write(json.dumps({"source_id": collection, "extracted_line": number,
                                           "song_source_id": identity, "fields": {"text": flags}}) + "\n")
    if counts["records"] != meta["counts"]["records"] or sha256_file(path) != meta["input_sha256"]:
        raise ValueError(f"Song count mismatch or file changed: {path}")
    return {"input": str(path), "sha256": meta["input_sha256"],
            "columns_checked": ["text"], "counts": dict(counts)}


def audit(structured_path, song_path, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    prior_hashes = {str(path): sha256_file(path) for path in (structured_path, song_path)}
    structured = json.loads(structured_path.read_text(encoding="utf-8"))
    songs = json.loads(song_path.read_text(encoding="utf-8"))
    if any(item["status"] != "review-only" or item["training_ready"] is not False
           for item in (structured, songs)):
        raise ValueError("Unexpected prior audit status")
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    sources = {}
    with (stage / "findings.jsonl").open("x", encoding="utf-8", newline="\n") as findings:
        for source_id, meta in structured["sources"].items():
            sources[source_id] = scan_csv(source_id, meta, findings)
        for collection in ("wikisource", "annamayya"):
            sources[collection] = scan_songs(collection, songs["collections"][collection], findings)
    for path, digest in prior_hashes.items():
        if sha256_file(Path(path)) != digest:
            raise ValueError(f"Prior audit changed: {path}")
    report = {
        "status": "review-only",
        "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "prior_audits_sha256": prior_hashes,
        "sources": sources,
        "findings": {"file": "findings.jsonl", "sha256": sha256_file(stage / "findings.jsonl")},
        "limitations": [
            "Only ASCII-style email addresses and selected Indian mobile-number formats are flagged.",
            "Patterns can match fictional, public, invalid or non-personal strings; findings require review.",
            "Names, addresses, identifiers, non-ASCII digits, other phone formats and other privacy risks are not comprehensively detected.",
            "Song text and listed CSV columns only were checked, not all fields or other datasets.",
            "The report contains references and indicator types, not matched values; no records are altered or approved.",
        ],
    }
    write_json(stage / "manifest.json", report)
    stage.rename(output)
    return report


if __name__ == "__main__":
    result = audit(STRUCTURED_AUDIT, SONG_AUDIT, OUTPUT)
    print(json.dumps({key: value["counts"] for key, value in result["sources"].items()}))
