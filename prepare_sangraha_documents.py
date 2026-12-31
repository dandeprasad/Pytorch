"""Prepare provenance-preserving Sangraha documents for quality review."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
import tempfile
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SOURCE_ID = "ai4bharat-sangraha-synthetic-telugu"
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
TELUGU = re.compile(r"[\u0c00-\u0c7f]")
SCHEMA = pa.schema(
    [
        ("doc_id", pa.string()),
        ("text", pa.string()),
        ("source_file", pa.string()),
        ("source_row", pa.int64()),
    ]
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_checksums(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            digest, separator, filename = line.rstrip("\r\n").partition("  ")
            if not separator or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
                raise ValueError(f"Invalid checksum on line {number}: {path}")
            name = Path(filename).name
            if not name or name in result:
                raise ValueError(f"Missing or duplicate checksum filename: {filename}")
            result[name] = digest.lower()
    return result


def preview(samples: list[dict[str, object]], kept: int) -> str:
    items = "".join(
        "<li><strong>"
        + html.escape(str(sample["doc_id"]))
        + "</strong><br><small>"
        + html.escape(str(sample["source_file"]))
        + ":"
        + str(sample["source_row"])
        + "</small><pre>"
        + html.escape(str(sample["text"]))
        + "</pre></li>"
        for sample in samples
    )
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        "<title>Sangraha document review</title>"
        "<style>body{font:16px/1.5 system-ui;max-width:1000px;margin:auto;padding:20px}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f7;padding:12px}"
        "li{margin:20px 0}</style></head><body>"
        "<h1>Sangraha synthetic Telugu: review samples</h1>"
        "<p>Candidate only: quality review, split and leakage checks remain pending. "
        f"{kept:,} documents retained. Samples are truncated to 2,000 characters.</p>"
        f"<ol>{items}</ol></body></html>"
    )


def normalized_record(row: dict, file: Path, source_row: int) -> tuple[str | None, str]:
    raw = row["text"]
    if raw is not None and not isinstance(raw, str):
        raise ValueError(f"Non-string text in {file.name} row {source_row}")
    text = unicodedata.normalize("NFC", (raw or "").strip())
    if len(text) < 20:
        return None, text
    doc_id = row["doc_id"]
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise ValueError(f"Missing document ID in {file.name} row {source_row}")
    return doc_id, text


def prepare(
    input_dir: Path, output_dir: Path, checksum_file: Path, max_files: int | None = None
) -> Path:
    files = sorted(input_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet inputs found in {input_dir}")
    total_files = len(files)
    if max_files is not None:
        if max_files < 1:
            raise ValueError("max_files must be positive")
        files = files[:max_files]
    checksums = read_checksums(checksum_file)
    missing = [file.name for file in files if file.name not in checksums]
    if missing:
        raise ValueError(f"Missing input checksums: {missing[:5]}")
    if output_dir.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output_dir.name + ".building-", dir=output_dir.parent))
    print(f"Writing candidate to staging directory: {staging}", flush=True)

    counts = {
        "input_rows": 0,
        "kept_rows": 0,
        "empty_rows": 0,
        "short_rows": 0,
        "duplicate_rows": 0,
        "conflicting_id_rows_preserved": 0,
        "rows_with_replacement_character": 0,
        "rows_with_control_character": 0,
        "rows_without_telugu_block": 0,
    }
    doc_ids: dict[str, bytes] = {}
    conflicting_ids: set[str] = set()
    seen_text: set[bytes] = set()
    samples: list[dict[str, object]] = []
    rng = random.Random(20261224)
    file_stats = []
    input_digests = {}

    for file in files:
        digest = sha256_file(file)
        if digest != checksums[file.name]:
            raise ValueError(f"Input checksum mismatch: {file}")
        source = pq.ParquetFile(file)
        if not {"doc_id", "text"}.issubset(source.schema_arrow.names):
            raise ValueError(f"Missing doc_id or text column: {file}")
        input_digests[file.name] = digest
        source_row = 0
        for batch in source.iter_batches(batch_size=1024, columns=["doc_id", "text"]):
            for row in batch.to_pylist():
                doc_id, text = normalized_record(row, file, source_row)
                source_row += 1
                if doc_id is None:
                    continue
                fingerprint = hashlib.sha256(text.encode("utf-8")).digest()
                previous = doc_ids.setdefault(doc_id, fingerprint)
                if previous != fingerprint:
                    conflicting_ids.add(doc_id)
        if source_row != source.metadata.num_rows:
            raise RuntimeError(f"Unexpected row count in {file}")
        print(f"Scanned IDs: {file.name}; {source_row:,} rows", flush=True)

    del doc_ids
    conflict_path = staging / "id-conflicts.jsonl"
    conflict_stream = conflict_path.open("w", encoding="utf-8", newline="\n")
    try:
        file_stats = write_documents(
            files, staging, counts, seen_text, conflicting_ids, input_digests,
            samples, rng, conflict_stream,
        )
    finally:
        conflict_stream.close()

    if counts["input_rows"] != sum(
        counts[name] for name in ("kept_rows", "empty_rows", "short_rows", "duplicate_rows")
    ):
        raise RuntimeError("Input and output row counts do not reconcile")
    if not counts["kept_rows"]:
        raise RuntimeError("No documents retained")
    samples_path = staging / "samples.jsonl"
    with samples_path.open("w", encoding="utf-8", newline="\n") as stream:
        for sample in samples:
            stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
    (staging / "preview.html").write_text(preview(samples, counts["kept_rows"]), encoding="utf-8")
    manifest = {
        "source_id": SOURCE_ID,
        "source_config": "synthetic/tel_Telu",
        "source_url": "https://huggingface.co/datasets/ai4bharat/sangraha",
        "dataset_license": "CC-BY-4.0",
        "status": "candidate-pending-quality-and-rights-review",
        "training_ready": False,
        "split": None,
        "complete_source": len(files) == total_files,
        "source_files_available": total_files,
        "source_files_processed": len(files),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "processing": [
            "Verify source SHA-256 against the existing source checksum list.",
            "Keep original document IDs, text line breaks, source filename and zero-based row.",
            "Strip surrounding whitespace, normalize NFC and exclude empty or shorter-than-20-character documents.",
            "Remove exact normalized text duplicates except records with conflicting IDs, which are all retained and reported.",
            "Count, but do not remove, replacement characters, control characters and records without Telugu-block characters.",
        ],
        "limitations": [
            "No manual quality review, near-duplicate analysis, PII screening, source-group split or benchmark leakage check.",
            "Document IDs do not by themselves prove that related source documents are independent.",
            "Attribution and underlying source rights must be reviewed before training.",
        ],
        "conflicting_ids": len(conflicting_ids),
        "conflict_report": {"file": conflict_path.name, "sha256": sha256_file(conflict_path)},
        "counts": counts,
        "files": file_stats,
    }
    (staging / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    staging.rename(output_dir)
    print(f"Candidate preparation complete: {output_dir}", flush=True)
    return output_dir


def write_documents(files, staging, counts, seen_text, conflicting_ids, input_digests,
                    samples, rng, conflict_stream):
    file_stats = []
    for file in files:
        source = pq.ParquetFile(file)
        destination = staging / file.name
        file_input = 0
        file_kept = 0
        with pq.ParquetWriter(destination, SCHEMA, compression="zstd") as writer:
            for batch in source.iter_batches(batch_size=1024, columns=["doc_id", "text"]):
                output_rows = []
                for row in batch.to_pylist():
                    source_row = file_input
                    file_input += 1
                    counts["input_rows"] += 1
                    doc_id, text = normalized_record(row, file, source_row)
                    if not text:
                        counts["empty_rows"] += 1
                        continue
                    if len(text) < 20:
                        counts["short_rows"] += 1
                        continue
                    fingerprint = hashlib.sha256(text.encode("utf-8")).digest()
                    if doc_id in conflicting_ids:
                        counts["conflicting_id_rows_preserved"] += 1
                        conflict_stream.write(json.dumps({
                            "doc_id": doc_id,
                            "source_file": file.name,
                            "source_row": source_row,
                            "text_sha256": fingerprint.hex(),
                        }, ensure_ascii=False) + "\n")
                    elif fingerprint in seen_text:
                        counts["duplicate_rows"] += 1
                        continue
                    seen_text.add(fingerprint)
                    counts["rows_with_replacement_character"] += "\ufffd" in text
                    counts["rows_with_control_character"] += bool(CONTROL.search(text))
                    counts["rows_without_telugu_block"] += not bool(TELUGU.search(text))
                    counts["kept_rows"] += 1
                    file_kept += 1
                    output_rows.append(
                        {"doc_id": doc_id, "text": text, "source_file": file.name, "source_row": source_row}
                    )
                    sample = {"doc_id": doc_id, "source_file": file.name, "source_row": source_row, "text": text[:2000]}
                    if len(samples) < 100:
                        samples.append(sample)
                    else:
                        index = rng.randrange(counts["kept_rows"])
                        if index < len(samples):
                            samples[index] = sample
                if output_rows:
                    writer.write_table(pa.Table.from_pylist(output_rows, schema=SCHEMA))
        if file_input != source.metadata.num_rows:
            raise RuntimeError(f"Unexpected row count in {file}")
        if sha256_file(file) != input_digests[file.name]:
            raise RuntimeError(f"Input changed during processing: {file}")
        file_stats.append(
            {
                "input_file": file.name,
                "input_sha256": input_digests[file.name],
                "input_rows": file_input,
                "output_file": destination.name,
                "output_sha256": sha256_file(destination),
                "output_rows": file_kept,
            }
        )
        print(
            f"{len(file_stats)}/{len(files)}: {file.name}; "
            f"{file_input:,} input, {file_kept:,} retained",
            flush=True,
        )

    return file_stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--checksum-file", required=True, type=Path)
    parser.add_argument("--max-files", type=int)
    args = parser.parse_args()
    prepare(args.input_dir, args.output_dir, args.checksum_file, args.max_files)


if __name__ == "__main__":
    main()
