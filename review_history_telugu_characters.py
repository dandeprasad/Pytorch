"""Create a read-only review of passages containing Telugu-block characters."""

from __future__ import annotations

import argparse
import html
import re
import tempfile
from pathlib import Path

import pyarrow.parquet as pq

from prepare_sangraha_documents import sha256_file
from prepare_telugu_history_pilot import REQUIRED


TELUGU_RUN = re.compile(r"[\u0c00-\u0c7f]+")
ASCII_WORD = re.compile(r"[A-Za-z]+")


def highlight_telugu(text: str) -> str:
    pieces = []
    position = 0
    for match in TELUGU_RUN.finditer(text):
        pieces.extend([
            html.escape(text[position:match.start()]),
            "<mark>" + html.escape(match.group()) + "</mark>",
        ])
        position = match.end()
    pieces.append(html.escape(text[position:]))
    return "".join(pieces)


def create_review(input_file: Path, expected_sha256: str, output: Path) -> int:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    if sha256_file(input_file) != expected_sha256:
        raise ValueError(f"Source checksum mismatch: {input_file}")
    source = pq.ParquetFile(input_file)
    if not REQUIRED.issubset(source.schema_arrow.names):
        raise ValueError("Source file lacks required passage fields")

    items = []
    row_index = 0
    for batch in source.iter_batches(batch_size=1024):
        for row in batch.to_pylist():
            text = row["text"]
            if text is not None and TELUGU_RUN.search(text):
                title = (
                    f"{row['passage_id']} — {row['source_key']}, "
                    f"pages {row['pdf_page_first']}–{row['pdf_page_last']}"
                )
                items.append(
                    "<li><details><summary>" + html.escape(title) + "</summary><p>"
                    "Source label: <strong>" + html.escape(str(row["script"]))
                    + "</strong>; zero-based source row: " + str(row_index)
                    + "; Telugu-block characters: "
                    + str(sum(len(match.group()) for match in TELUGU_RUN.finditer(text)))
                    + "; ASCII letter sequences: " + str(len(ASCII_WORD.findall(text)))
                    + "</p><pre>" + highlight_telugu(text) + "</pre></details></li>"
                )
            row_index += 1
    if row_index != source.metadata.num_rows:
        raise RuntimeError("Scanned row count does not match the source metadata")
    if sha256_file(input_file) != expected_sha256:
        raise RuntimeError(f"Source changed during review generation: {input_file}")

    document = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Telugu History source passage review</title>"
        "<style>body{font:16px/1.5 system-ui;max-width:1100px;margin:auto;padding:20px}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f7;padding:12px}"
        "li{margin:12px 0}summary{cursor:pointer}mark{background:#ffdf75}</style></head><body>"
        "<h1>Telugu History: passages containing Telugu characters</h1>"
        f"<p>{len(items)} passages from {row_index:,} rows in "
        + html.escape(input_file.name) + ". Open each item to read its complete original text. "
        "Highlighted characters are in the Telugu Unicode block.</p>"
        "<p>The source-provided labels are not verified language classifications. "
        "Telugu characters may be meaningful text or OCR artifacts. No filtering, "
        "translation or changes to the source were made. This page does not record "
        "review decisions and may contain private information.</p>"
        "<p>Source SHA-256: <code>" + html.escape(expected_sha256) + "</code></p><ol>"
        + "".join(items) + "</ol></body></html>"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as temp:
        staging = Path(temp) / output.name
        staging.write_text(document, encoding="utf-8")
        staging.rename(output)
    print(f"Review: {output}; passages: {len(items)}")
    return len(items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_file", type=Path)
    parser.add_argument("expected_sha256")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    create_review(args.input_file, args.expected_sha256, args.output)
