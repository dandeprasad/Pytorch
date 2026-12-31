"""Prepare one Telugu History passage file for provenance-preserving review."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import tempfile
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from prepare_sangraha_documents import read_checksums, sha256_file


CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
TELUGU = re.compile(r"[\u0c00-\u0c7f]")
UNKNOWN = re.compile(r"<unk>", re.IGNORECASE)
REQUIRED = {
    "passage_id", "source_key", "pdf_page_first", "pdf_page_last",
    "words", "script", "text",
}


def review_html(counts: dict, scripts: dict, samples: list[dict]) -> str:
    metrics = "".join(
        f"<li>{html.escape(key.replace('_', ' '))}: {value:,}</li>"
        for key, value in counts.items()
    )
    script_items = "".join(
        f"<li>{html.escape(name)}: {count:,}</li>"
        for name, count in sorted(scripts.items())
    )
    sample_items = "".join(
        "<li><strong>"
        + html.escape(str(row["passage_id"]))
        + "</strong> &mdash; "
        + html.escape(str(row["source_key"]))
        + ", pages "
        + html.escape(str(row["pdf_page_first"]))
        + "–"
        + html.escape(str(row["pdf_page_last"]))
        + ", script "
        + html.escape(str(row["script"]))
        + "<pre>"
        + html.escape(row["text"] if row["text"] is not None else "[null]")
        + "</pre></li>"
        for row in samples
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Telugu History pilot review</title>"
        "<style>body{font:16px/1.5 system-ui;max-width:1000px;margin:auto;padding:20px}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f7;padding:12px}"
        "li{margin:8px 0}</style></head><body>"
        "<h1>Telugu History: one-file pilot</h1>"
        "<p>Review candidate only, not training-ready. All input rows are preserved; "
        "text is NFC-normalized and surrounding whitespace is stripped. "
        "Duplicate counts are limited to this file; script labels come from the source. "
        "Samples show full passage text. OCR, rights, privacy and leakage review remain pending.</p>"
        f"<h2>Counts</h2><ul>{metrics}</ul>"
        f"<h2>Source script labels</h2><ul>{script_items}</ul>"
        f"<h2>Review samples</h2><ol>{sample_items}</ol></body></html>"
    )


def prepare(input_file: Path, output_dir: Path, checksum_file: Path) -> Path:
    if output_dir.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite: {output_dir}")
    expected = read_checksums(checksum_file).get(input_file.name)
    if expected is None:
        raise ValueError(f"No recorded checksum for {input_file}")
    source_digest = sha256_file(input_file)
    if source_digest != expected:
        raise ValueError(f"Input checksum mismatch: {input_file}")

    source = pq.ParquetFile(input_file)
    schema = source.schema_arrow
    if not REQUIRED.issubset(schema.names):
        raise ValueError(f"Missing required fields: {sorted(REQUIRED - set(schema.names))}")
    if {"source_file", "source_row"} & set(schema.names):
        raise ValueError("Input already contains source_file or source_row")
    if not pa.types.is_string(schema.field("text").type):
        raise ValueError("Input text must be a string column")
    output_schema = schema.append(pa.field("source_file", pa.string())).append(
        pa.field("source_row", pa.int64())
    )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output_dir.name + ".building-", dir=output_dir.parent))
    print(f"Writing pilot to staging directory: {staging}", flush=True)
    output_file = staging / input_file.name
    counts = dict.fromkeys(
        [
            "input_rows", "retained_rows", "text_changed", "empty_or_null_text",
            "short_text_under_20", "duplicate_text_rows", "repeated_passage_id_rows",
            "missing_provenance_rows", "rows_with_unknown_marker",
            "rows_with_replacement_character", "rows_with_control_character",
            "rows_without_telugu_block",
        ],
        0,
    )
    scripts: Counter[str] = Counter()
    sampled_scripts: Counter[str] = Counter()
    samples: list[dict] = []
    seen_text: set[str] = set()
    seen_ids: set[str] = set()

    with pq.ParquetWriter(output_file, output_schema, compression="zstd") as writer:
        for batch in source.iter_batches(batch_size=1024):
            rows = batch.to_pylist()
            for row in rows:
                source_row = counts["input_rows"]
                counts["input_rows"] += 1
                original = row["text"]
                text = unicodedata.normalize("NFC", original.strip()) if original is not None else None
                counts["text_changed"] += text != original
                counts["empty_or_null_text"] += not text
                counts["short_text_under_20"] += text is not None and 0 < len(text) < 20
                counts["rows_with_unknown_marker"] += bool(text and UNKNOWN.search(text))
                counts["rows_with_replacement_character"] += bool(text and "\ufffd" in text)
                counts["rows_with_control_character"] += bool(text and CONTROL.search(text))
                counts["rows_without_telugu_block"] += not text or not TELUGU.search(text)
                if text is not None:
                    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                    counts["duplicate_text_rows"] += digest in seen_text
                    seen_text.add(digest)
                passage_id = row["passage_id"]
                if passage_id:
                    counts["repeated_passage_id_rows"] += passage_id in seen_ids
                    seen_ids.add(passage_id)
                counts["missing_provenance_rows"] += (
                    not passage_id or not row["source_key"]
                    or row["pdf_page_first"] is None or row["pdf_page_last"] is None
                )
                label = row["script"] if row["script"] else "(missing)"
                scripts[label] += 1
                row["text"] = text
                row["source_file"] = input_file.name
                row["source_row"] = source_row
                if sampled_scripts[label] < 5:
                    samples.append(row.copy())
                    sampled_scripts[label] += 1
            writer.write_table(pa.Table.from_pylist(rows, schema=output_schema))
            counts["retained_rows"] += len(rows)

    if counts["input_rows"] != source.metadata.num_rows or counts["retained_rows"] != counts["input_rows"]:
        raise RuntimeError("Pilot input and output row counts do not match")
    if sha256_file(input_file) != source_digest:
        raise RuntimeError(f"Input changed during preparation: {input_file}")
    (staging / "samples.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in samples),
        encoding="utf-8",
    )
    (staging / "preview.html").write_text(review_html(counts, dict(scripts), samples), encoding="utf-8")
    manifest = {
        "source_id": "telugu-history-public-domain",
        "source_url": "https://huggingface.co/datasets/opentelugu/telugu-history-public-domain",
        "dataset_license": "CC0-1.0 compilation; underlying source rights require review",
        "status": "pilot-pending-quality-and-rights-review",
        "training_ready": False,
        "complete_source": False,
        "split": None,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_file": str(input_file),
        "input_sha256": source_digest,
        "output_file": output_file.name,
        "output_sha256": sha256_file(output_file),
        "processing": [
            "Verify the recorded input SHA-256 before processing and check it again afterward.",
            "Keep every input row and original fields; add source filename and zero-based row.",
            "Normalize non-null text to NFC and strip surrounding whitespace.",
            "Report potential issues without removing records or markers.",
        ],
        "limitations": [
            "Only one input file was processed; sample script labels are not independently verified.",
            "OCR quality, underlying rights, privacy, cross-source duplicates and leakage require review.",
            "No language filtering, source-group split, tokenizer or training was performed.",
        ],
        "counts": counts,
        "source_script_counts": dict(sorted(scripts.items())),
    }
    (staging / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    staging.rename(output_dir)
    print(f"Pilot preparation complete: {output_dir}", flush=True)
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_file", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("checksum_file", type=Path)
    args = parser.parse_args()
    prepare(args.input_file, args.output_dir, args.checksum_file)
