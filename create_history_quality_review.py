"""Create a small, read-only review list for the Telugu History pilot."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from prepare_sangraha_documents import sha256_file


ASCII_WORD = re.compile(r"[A-Za-z]+")


def create_review_list(pilot_dir: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    manifest = json.loads((pilot_dir / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["outputs"]["telugu"]
    if Path(entry["file"]).name != entry["file"]:
        raise ValueError("Invalid Telugu pilot filename")
    input_file = pilot_dir / entry["file"]
    input_hash = sha256_file(input_file)
    if input_hash != entry["sha256"]:
        raise ValueError(f"Pilot file checksum mismatch: {input_file}")

    counts: Counter[str] = Counter()
    categories: dict[str, list[dict]] = {
        "latin": [], "devanagari": [], "baseline": [],
    }
    category_sources: dict[str, set[str]] = {key: set() for key in categories}
    seen: dict[bytes, dict] = {}
    duplicates: dict[bytes, list[dict]] = {}
    for batch in pq.ParquetFile(input_file).iter_batches(batch_size=1024):
        for row in batch.to_pylist():
            if row["script"] != "telugu" or not isinstance(row["text"], str):
                raise ValueError("Expected Telugu-labeled passages with text")
            text = row["text"]
            counts["total"] += 1
            ascii_words = len(ASCII_WORD.findall(text))
            devanagari = any("\u0900" <= char <= "\u097f" for char in text)
            conditions = {
                "latin": ascii_words > 20,
                "devanagari": devanagari and ascii_words == 0,
                "baseline": not devanagari and ascii_words == 0,
            }
            for name, matches in conditions.items():
                if matches:
                    counts[name] += 1
                    if len(categories[name]) < 5 and row["source_key"] not in category_sources[name]:
                        categories[name].append(row)
                        category_sources[name].add(row["source_key"])
            digest = hashlib.sha256(
                unicodedata.normalize("NFC", text.strip()).encode("utf-8")
            ).digest()
            if digest in seen:
                duplicates.setdefault(digest, [seen[digest]]).append(row)
            else:
                seen[digest] = row
    if counts["total"] != manifest["counts"]["telugu_rows"]:
        raise RuntimeError("Pilot row count does not match the manifest")
    if sha256_file(input_file) != input_hash:
        raise RuntimeError("Pilot file changed during review generation")

    def card(row: dict) -> str:
        title = (
            f"{row['passage_id']} — {row['source_key']}, "
            f"pages {row['pdf_page_first']}–{row['pdf_page_last']}"
        )
        return (
            "<li><details><summary>" + html.escape(title) + "</summary><p>Source file: "
            + html.escape(str(row["source_file"])) + "; zero-based row: "
            + html.escape(str(row["source_row"])) + "</p><pre>"
            + html.escape(row["text"]) + "</pre></details></li>"
        )

    def section(title: str, explanation: str, rows: list[dict]) -> str:
        return (
            "<section><h2>" + html.escape(title) + "</h2><p>"
            + html.escape(explanation) + "</p><ol>"
            + "".join(card(row) for row in rows) + "</ol></section>"
        )

    duplicate_groups = list(duplicates.values())[:2]
    duplicate_html = "".join(
        f"<h3>Exact duplicate group {number}</h3><ol>"
        + "".join(card(row) for row in group)
        + "</ol>"
        for number, group in enumerate(duplicate_groups, 1)
    )
    document = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Telugu History pilot quality review</title>"
        "<style>body{font:16px/1.5 system-ui;max-width:1100px;margin:auto;padding:20px}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f7;padding:12px}"
        "li{margin:12px 0}summary{cursor:pointer}</style></head><body>"
        "<h1>Telugu History pilot: quality review</h1>"
        f"<p>Read-only review of {counts['total']:,} Telugu-labeled passages. "
        "These examples are deliberately selected from different sources where possible; "
        "they are not a statistical sample. Categories are heuristics, not language or "
        "quality judgments. Open each item for its full text and provenance.</p>"
        "<p>The data and original passages are unchanged. Decisions are not recorded here; "
        "the pilot is not training-ready.</p>"
        + section(
            "More than 20 ASCII words",
            f"{counts['latin']:,} passages match. Latin characters may be English, "
            "names, transliteration or OCR noise.",
            categories["latin"],
        )
        + section(
            "Devanagari characters, no ASCII words",
            f"{counts['devanagari']:,} passages match. Character blocks do not "
            "establish a language or indicate an error.",
            categories["devanagari"],
        )
        + section(
            "Comparison: no ASCII words or Devanagari",
            f"{counts['baseline']:,} passages match. This does not establish OCR quality.",
            categories["baseline"],
        )
        + "<section><h2>Exact duplicate groups</h2><p>"
        + f"{len(duplicates):,} normalized exact-text groups were found. "
        + "Different IDs or pages may carry distinct provenance; no rows were removed.</p>"
        + duplicate_html + "</section></body></html>"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent,
        prefix=output.name + ".building-", delete=False,
    ) as stream:
        stream.write(document)
        staging = Path(stream.name)
    staging.rename(output)
    print(f"Review list: {output}")
    print(f"Examples: {sum(map(len, categories.values()))} category samples, "
          f"{sum(len(group) for group in duplicate_groups)} duplicate records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    create_review_list(args.pilot_dir, args.output)
