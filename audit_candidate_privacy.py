"""Flag limited contact-information patterns in selected candidate datasets."""

import hashlib
import json
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

from audit_arc_exact_overlap import source_chunks
from audit_privacy_indicators import indicators
from prepare_indiccorpv2_candidate import sha256_file, write_json


ROOT = Path(r"E:\TeluguLLM")
OUTPUT = ROOT / "manifests" / "candidate-privacy-indicators-2026-12-31"
SOURCES = ("gutenberg", "wikisource", "internet-archive", "samanantar", "indiccorpv2", "sangraha")


def field_value(row, field):
    value = row
    for key in field.split("."):
        value = value[int(key)] if isinstance(value, list) else value[key]
    if not isinstance(value, str):
        raise ValueError(f"Expected a string for field {field}")
    return value


def scan_chunk(chunk, findings):
    path = chunk["path"]
    if chunk["format"] not in {"jsonl", "text", "parquet"}:
        raise ValueError(f"Unsupported candidate format: {path}")
    counts = Counter({"records": 0, "records_with_indicators": 0,
                      "possible_email": 0, "possible_indian_mobile": 0})
    def check(row, number):
        fields = {field: indicators(field_value(row, field)) for field in chunk["fields"]}
        fields = {field: flags for field, flags in fields.items() if flags}
        counts["records"] += 1
        if fields:
            counts["records_with_indicators"] += 1
            counts.update({flag for flags in fields.values() for flag in flags})
            findings.write(json.dumps({"candidate_file": str(path), "record_number": number,
                                       "fields": fields}) + "\n")

    if chunk["format"] == "parquet":
        if sha256_file(path) != chunk["sha256"]:
            raise ValueError(f"Candidate checksum mismatch: {path}")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=chunk["fields"]):
            for row in batch.to_pylist():
                check(row, counts["records"] + 1)
        input_hash = chunk["sha256"]
    else:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for number, line in enumerate(stream, 1):
                digest.update(line)
                text = line.decode("utf-8")
                row = {"text": text} if chunk["format"] == "text" else json.loads(text)
                check(row, number)
        input_hash = digest.hexdigest()
    if (input_hash != chunk["sha256"] or sha256_file(path) != chunk["sha256"]
            or counts["records"] != chunk["records"]):
        raise ValueError(f"Candidate checksum, count or stability failure: {path}")
    return counts


def audit(workspace, source, output):
    if source not in SOURCES:
        raise ValueError(f"Unsupported candidate source: {source}")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    manifest_path, chunks = source_chunks(workspace, source)
    manifest_hash = sha256_file(manifest_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    totals = Counter()
    with (stage / "findings.jsonl").open("x", encoding="utf-8", newline="\n") as findings:
        for index, chunk in enumerate(chunks, 1):
            totals.update(scan_chunk(chunk, findings))
            print(f"{source}: {index}/{len(chunks)} files, {totals['records']:,} records", flush=True)
    if sha256_file(manifest_path) != manifest_hash:
        raise ValueError("Candidate manifest changed")
    report = {
        "status": "review-only", "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source, "candidate_manifest": str(manifest_path),
        "candidate_manifest_sha256": manifest_hash,
        "counts": dict(totals),
        "findings": {"file": "findings.jsonl", "sha256": sha256_file(stage / "findings.jsonl")},
        "limitations": [
            "Only selected candidate fields and ASCII-style emails and selected Indian mobile formats were checked.",
            "The IndicCorp review sidecar and other non-candidate or omitted source records were not scanned.",
            "Patterns can match fictional, public, invalid or non-personal strings; findings require review.",
            "Names, addresses, identifiers, non-ASCII digits, other phone formats and other privacy risks are not comprehensively detected.",
            "Only references and pattern types are retained; no records are altered or approved.",
        ],
    }
    write_json(stage / "manifest.json", report)
    stage.rename(output)
    return report


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in SOURCES:
        raise SystemExit(f"Usage: python audit_candidate_privacy.py <{'|'.join(SOURCES)}>")
    print(json.dumps(audit(ROOT, sys.argv[1], OUTPUT / sys.argv[1])["counts"]))
