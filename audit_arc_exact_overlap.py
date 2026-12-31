"""Check candidate records for exact normalized held-out ARC question stems."""

import hashlib
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

from prepare_indiccorpv2_candidate import sha256_file, write_json


WORKSPACE = Path(r"E:\TeluguLLM")
OUTPUT = WORKSPACE / "manifests" / "arc-exact-overlap-2026-12-31"
SOURCES = ("annamayya", "gutenberg", "wikisource", "internet-archive",
           "dakshina", "samanantar", "indiccorpv2", "sangraha")


def normalize(text):
    if not isinstance(text, str):
        raise ValueError("Expected text to be a string")
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


def load_benchmark(workspace):
    base = workspace / "01_raw" / "text" / "telugu" / "Indic-Benchmark" / "telugu-arc-c-2.5k"
    raw = base / "data" / "train-00000-of-00001.parquet"
    checksum = workspace / "checks" / "indic-benchmark-telugu-arc.sha256"
    entries = checksum.read_text(encoding="utf-8-sig").splitlines()
    if len(entries) != 1:
        raise ValueError("Expected one benchmark checksum")
    expected, separator, historical = entries[0].partition("  ")
    if (not separator or len(expected) != 64
            or Path(historical).name != raw.name or sha256_file(raw) != expected.lower()):
        raise ValueError("Benchmark raw checksum mismatch")
    derived = workspace / "07_evaluation" / "indic-benchmark-telugu-arc" / "records.jsonl"
    derived_hash = sha256_file(derived)
    with derived.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    original = pq.read_table(raw, columns=["id", "question"]).to_pylist()
    if len(records) != 2525 or len(original) != len(records):
        raise ValueError("Unexpected held-out benchmark record count")
    stems = defaultdict(list)
    ids = set()
    for raw_row, row in zip(original, records):
        if (row["id"] != raw_row["id"] or row["question"]["stem"] != raw_row["question"]["stem"]
                or not isinstance(row["id"], str) or row["id"] in ids):
            raise ValueError("Benchmark record identity or source mismatch")
        ids.add(row["id"])
        stem = normalize(row["question"]["stem"])
        if not stem:
            raise ValueError("Empty held-out benchmark stem")
        stems[stem].append(row["id"])
    if sha256_file(raw) != expected.lower() or sha256_file(derived) != derived_hash:
        raise ValueError("Benchmark inputs changed during verification")
    return stems, {"raw": str(raw), "raw_sha256": expected.lower(),
                   "derived": str(derived), "derived_sha256": derived_hash,
                   "records": len(records), "unique_normalized_stems": len(stems)}


def source_chunks(workspace, source):
    root = workspace / "03_clean"
    names = {
        "annamayya": "ieee-annamayya-candidate-v2",
        "gutenberg": "gutenberg-ebooks-candidate-v1",
        "wikisource": "wikisource-ebooks-candidate-v1",
        "internet-archive": "internet-archive-ocr-candidate-v1",
        "dakshina": "dakshina-train-candidate-v1",
        "samanantar": "samanantar-parallel-candidate-v1",
        "indiccorpv2": "indiccorpv2-candidate-v1",
        "sangraha": "sangraha-synthetic-full-no-unk",
    }
    manifest_path = root / names[source] / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["training_ready"] is not False:
        raise ValueError(f"Unexpected candidate readiness: {manifest_path}")
    base = manifest_path.parent
    if source in {"annamayya", "gutenberg", "wikisource", "internet-archive"}:
        kept_name = "songs.jsonl" if source == "annamayya" else "passages.jsonl"
        count_name = "candidate_rows" if source == "annamayya" else "kept_rows"
        files = [(kept_name, manifest["counts"][count_name]), ("review.jsonl", manifest["counts"]["review_rows"])]
        chunks = [{"path": base / name, "sha256": manifest["outputs"][name]["sha256"], "records": count,
                   "format": "jsonl", "fields": ["text"]} for name, count in files]
    elif source == "dakshina":
        chunks = [{"path": base / data["output"], "sha256": data["output_sha256"],
                   "records": data["counts"]["records"], "format": "jsonl",
                   "fields": ["text"] if kind == "native_wikipedia" else ["fields.0", "fields.1"]}
                  for kind, data in manifest["datasets"].items()]
    elif source == "samanantar":
        chunks = [{"path": base / item["output"], "sha256": item["output_sha256"],
                   "records": item["records"], "format": "jsonl", "fields": ["source", "target"]}
                  for item in manifest["shards"]]
    elif source == "indiccorpv2":
        chunks = [{"path": base / item["output"], "sha256": item["output_sha256"],
                   "records": item["counts"]["kept_rows"], "format": "text", "fields": ["text"]}
                  for item in manifest["shards"]]
    else:
        chunks = [{"path": base / item["output_file"], "sha256": item["output_sha256"],
                   "records": item["output_rows"], "format": "parquet", "fields": ["text"]}
                  for item in manifest["files"]]
    return manifest_path, chunks


def scan_chunk(chunk, stems):
    path = chunk["path"]
    expected = chunk["sha256"]
    counts = Counter({"records": 0, "fields_compared": 0, "empty_fields": 0, "matching_fields": 0})
    matches = []
    if chunk["format"] not in {"parquet", "text", "jsonl"}:
        raise ValueError(f"Unknown candidate format: {chunk['format']}")

    def check(row, number):
        for field in chunk["fields"]:
            value = row
            for key in field.split("."):
                value = value[int(key)] if isinstance(value, list) else value[key]
            normalized = normalize(value)
            counts["fields_compared"] += 1
            if not normalized:
                counts["empty_fields"] += 1
            if normalized in stems:
                matches.append({"file": str(path), "record_number": number, "field": field,
                                "benchmark_ids": stems[normalized]})
                counts["matching_fields"] += 1

    if chunk["format"] == "parquet":
        if sha256_file(path) != expected:
            raise ValueError(f"Candidate checksum mismatch: {path}")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=["text"]):
            for row in batch.to_pylist():
                counts["records"] += 1
                check(row, counts["records"])
        if sha256_file(path) != expected:
            raise ValueError(f"Candidate changed during scan: {path}")
    else:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for number, line in enumerate(stream, 1):
                digest.update(line)
                text = line.decode("utf-8")
                row = {"text": text} if chunk["format"] == "text" else json.loads(text)
                counts["records"] += 1
                check(row, number)
        if digest.hexdigest() != expected or sha256_file(path) != expected:
            raise ValueError(f"Candidate checksum mismatch or changed during scan: {path}")
    if counts["records"] != chunk["records"]:
        raise ValueError(f"Candidate record count mismatch: {path}")
    return counts, matches


def audit(workspace, source, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    stems, benchmark = load_benchmark(workspace)
    manifest_path, chunks = source_chunks(workspace, source)
    manifest_hash = sha256_file(manifest_path)
    totals = Counter()
    matches = []
    for index, chunk in enumerate(chunks, 1):
        counts, found = scan_chunk(chunk, stems)
        totals.update(counts)
        matches.extend(found)
        print(f"{source}: {index}/{len(chunks)} files, {totals['records']:,} records", flush=True)
    if sha256_file(manifest_path) != manifest_hash:
        raise ValueError("Candidate manifest changed during scan")
    report = {
        "status": "exact-overlap-audit-only",
        "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "candidate_manifest": str(manifest_path),
        "candidate_manifest_sha256": manifest_hash,
        "benchmark": benchmark,
        "counts": dict(totals),
        "matches": matches,
        "processing": [
            "Compare each selected full candidate field with each benchmark question stem after NFC, whitespace collapse and case folding.",
            "Verify candidate files and the raw benchmark checksums; confirm raw and derived benchmark IDs and stems match.",
            "Record source positions and benchmark IDs without copying question or candidate text.",
        ],
        "limitations": [
            "Only exact full-field matches against Telugu ARC question stems are detected.",
            "Substrings, paraphrases, translations, near duplicates, answer choices and other benchmarks were not checked.",
            "A zero match count is not proof of no benchmark leakage or cross-split separation.",
            "OCR page-index data and other source collections are outside this source-specific scan.",
            "No match is removed and no training or split approval is granted.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    return report


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in SOURCES:
        raise SystemExit(f"Usage: python audit_arc_exact_overlap.py <{'|'.join(SOURCES)}>")
    audit(WORKSPACE, sys.argv[1], OUTPUT / f"{sys.argv[1]}.json")
