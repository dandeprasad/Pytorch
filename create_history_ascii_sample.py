"""Create a small review sample of ASCII-heavy Telugu History candidates."""

from __future__ import annotations

import argparse
import html
import json
import tempfile
from pathlib import Path

import pyarrow.parquet as pq

from create_history_quality_review import ASCII_WORD
from prepare_sangraha_documents import sha256_file
from screen_history_telugu_ratio import classify


def highlight_ascii(text: str) -> str:
    pieces = []
    position = 0
    for match in ASCII_WORD.finditer(text):
        pieces.extend([
            html.escape(text[position:match.start()]),
            "<mark>" + html.escape(match.group()) + "</mark>",
        ])
        position = match.end()
    pieces.append(html.escape(text[position:]))
    return "".join(pieces)


def create_sample(screened_dir: Path, output: Path) -> int:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    manifest_path = screened_dir / "manifest.json"
    manifest_hash = sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    per_file = []
    checked = []
    total = 0
    for item in manifest["files"]:
        entry = item["outputs"]["accepted"]
        if Path(entry["file"]).name != entry["file"]:
            raise ValueError("Invalid accepted filename")
        input_path = screened_dir / entry["file"]
        if sha256_file(input_path) != entry["sha256"]:
            raise ValueError(f"Accepted file checksum mismatch: {input_path}")
        source_name = Path(item["input_file"]).name
        low, high = [], []
        file_rows = 0
        for batch in pq.ParquetFile(input_path).iter_batches(batch_size=1024):
            for row in batch.to_pylist():
                file_rows += 1
                category, telugu, all_letters = classify(row["text"])
                if (
                    category != "accepted" or row["source_file"] != source_name
                    or row["telugu_letters_marks"] != telugu
                    or row["all_letters_marks"] != all_letters
                ):
                    raise ValueError(f"Invalid accepted record in {input_path}")
                count = len(ASCII_WORD.findall(row["text"]))
                if count > 20:
                    total += 1
                    (low if count <= 50 else high).append((row, count))
        if file_rows != item["counts"]["accepted"]:
            raise ValueError(f"Accepted row count mismatch: {input_path}")
        per_file.append((low, high))
        checked.append((input_path, entry["sha256"]))
    if sha256_file(manifest_path) != manifest_hash:
        raise RuntimeError("Manifest changed during sample generation")
    for path, digest in checked:
        if sha256_file(path) != digest:
            raise RuntimeError(f"Accepted file changed during sample generation: {path}")

    sample = []
    used_books = set()
    for low, high in per_file:
        chosen = set()
        for primary, other in ((low, high), (high, low)):
            pool = [
                candidate for candidate in primary
                if (candidate[0]["source_file"], candidate[0]["source_row"]) not in chosen
            ]
            if not pool:
                pool = [
                    candidate for candidate in other
                    if (candidate[0]["source_file"], candidate[0]["source_row"]) not in chosen
                ]
            if not pool:
                continue
            books = sorted({str(candidate[0]["source_key"]) for candidate in pool})
            selected_book = next((book for book in books if book not in used_books), books[0])
            book_rows = sorted(
                (candidate for candidate in pool if str(candidate[0]["source_key"]) == selected_book),
                key=lambda candidate: candidate[0]["source_row"],
            )
            row, count = book_rows[len(book_rows) // 2]
            sample.append((row, count))
            chosen.add((row["source_file"], row["source_row"]))
            used_books.add(selected_book)

    cards = []
    for row, count in sample:
        title = (
            f"{row['passage_id']} — {row['source_key']}, "
            f"pages {row['pdf_page_first']}–{row['pdf_page_last']}"
        )
        percent = 100 * row["telugu_letters_marks"] / row["all_letters_marks"]
        cards.append(
            "<li><details><summary>" + html.escape(title) + "</summary><p>Source file: "
            + html.escape(str(row["source_file"])) + "; zero-based row: "
            + str(row["source_row"]) + "; source label: " + html.escape(str(row["script"]))
            + f"; ASCII letter sequences: {count}; Telugu: {percent:.2f}% "
            + f"({row['telugu_letters_marks']} / {row['all_letters_marks']} letter/mark code points)."
            + "</p><pre>" + highlight_ascii(row["text"]) + "</pre></details></li>"
        )
    document = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>ASCII-heavy Telugu History sample</title>"
        "<style>body{font:16px/1.5 system-ui;max-width:1100px;margin:auto;padding:20px}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f7;padding:12px}"
        "li{margin:12px 0}summary{cursor:pointer}mark{background:#ffdf75}</style></head><body>"
        "<h1>Review sample: candidates with ASCII letter sequences</h1>"
        f"<p>{len(sample)} examples from {total:,} accepted candidates with more than "
        "20 ASCII letter sequences. Up to two examples per source file are selected "
        "to vary book keys and sequence counts; this is not a statistical sample.</p>"
        "<p>Open each item to read its complete original text and provenance. ASCII "
        "sequences are highlighted; they may be English, names, transliteration or "
        "OCR noise. Telugu percentages and source labels do not establish quality.</p>"
        "<p>No passages were changed or removed. This page does not record decisions "
        "and may contain private information.</p><ol>"
        + "".join(cards) + "</ol></body></html>"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as temp:
        staging = Path(temp) / output.name
        staging.write_text(document, encoding="utf-8")
        staging.rename(output)
    print(f"Review sample: {output}; examples: {len(sample)}; matched candidates: {total}")
    return len(sample)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screened_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    create_sample(args.screened_dir, args.output)
