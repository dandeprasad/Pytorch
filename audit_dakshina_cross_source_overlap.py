"""Find selected Dakshina held-out native sentences in other candidates."""

import hashlib
import json
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

from audit_arc_exact_overlap import normalize, source_chunks
from audit_dakshina_heldout_overlap import CHECKSUMS, RAW, checksums, load_heldout
from prepare_indiccorpv2_candidate import sha256_file, write_json


ROOT = Path(r"E:\TeluguLLM")
OUTPUT = ROOT / "manifests" / "dakshina-cross-source-overlap-2026-12-31"
SOURCES = ("annamayya", "gutenberg", "wikisource", "internet-archive", "samanantar", "indiccorpv2", "sangraha")


def scan_chunk(chunk, source, native, findings):
    path = chunk["path"]
    field = "target" if source == "samanantar" else "text"
    counts = Counter({"records": 0, "matching_records": 0})
    if chunk["format"] not in {"jsonl", "text", "parquet"}:
        raise ValueError(f"Unsupported candidate format: {path}")

    def check(row, number):
        matches = native.get(normalize(row[field]), [])
        counts["records"] += 1
        if matches:
            counts["matching_records"] += 1
            counts.update({f"matched_{match['set']}" for match in matches})
            findings.write(json.dumps({"candidate_file": str(path), "record_number": number,
                                       "field": field, "heldout_matches": matches}) + "\n")

    if chunk["format"] == "parquet":
        if sha256_file(path) != chunk["sha256"]:
            raise ValueError(f"Candidate checksum mismatch: {path}")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=[field]):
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


def audit(workspace, raw, checksum_file, source, output):
    if source not in SOURCES:
        raise ValueError(f"Unsupported source: {source}")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    checksum_hash = sha256_file(checksum_file)
    native, _, _, heldout = load_heldout(raw, checksums(checksum_file))
    manifest_path, chunks = source_chunks(workspace, source)
    manifest_hash = sha256_file(manifest_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    totals = Counter()
    with (stage / "matches.jsonl").open("x", encoding="utf-8", newline="\n") as findings:
        for index, chunk in enumerate(chunks, 1):
            totals.update(scan_chunk(chunk, source, native, findings))
            print(f"{source}: {index}/{len(chunks)} files, {totals['records']:,} records", flush=True)
    if sha256_file(manifest_path) != manifest_hash or sha256_file(checksum_file) != checksum_hash:
        raise ValueError("Manifest or held-out checksum list changed")
    for meta in heldout.values():
        if sha256_file(Path(meta["path"])) != meta["sha256"]:
            raise ValueError("Held-out file changed")
    report = {
        "status": "review-only", "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source, "candidate_manifest": str(manifest_path),
        "candidate_manifest_sha256": manifest_hash,
        "heldout": heldout, "checksum_file": str(checksum_file), "checksum_sha256": checksum_hash,
        "counts": dict(totals),
        "matches": {"file": "matches.jsonl", "sha256": sha256_file(stage / "matches.jsonl")},
        "method": "NFC, whitespace collapse and casefold; compare the complete selected text field with selected Dakshina held-out native sentences.",
        "limitations": [
            "The local Wikipedia validation file lacks a historical checksum; its hash is a local baseline, not verified provenance.",
            "Only selected held-out native files and full-field exact matches are checked; paraphrases, substrings and near-duplicates are not.",
            "Samanantar checks only the Telugu target field; the IndicCorp quality-review sidecar is not checked.",
            "Set-specific counts can overlap. No records are altered, split or approved for training.",
        ],
    }
    write_json(stage / "manifest.json", report)
    stage.rename(output)
    return report


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in SOURCES:
        raise SystemExit(f"Usage: python audit_dakshina_cross_source_overlap.py <{'|'.join(SOURCES)}>")
    print(json.dumps(audit(ROOT, RAW, CHECKSUMS, sys.argv[1], OUTPUT / sys.argv[1])["counts"]))
