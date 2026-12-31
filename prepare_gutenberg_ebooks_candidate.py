"""Recover source-book provenance for extracted Project Gutenberg text."""

import hashlib
import json
import tempfile
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from prepare_indiccorpv2_candidate import quality_flags, sha256_file
from process_gutenberg_epubs import extract_epub


WORKSPACE = Path(r"E:\TeluguLLM")
RAW = WORKSPACE / "01_raw" / "text" / "ebooks" / "Telugu_Ebooks"
EXTRACTED = WORKSPACE / "02_extracted" / "ebooks" / "project-gutenberg" / "shards" / "shard-00000.txt"
CHECKSUMS = WORKSPACE / "checks" / "project-gutenberg-telugu.sha256"
CATALOG = WORKSPACE / "manifests" / "catalog" / "project-gutenberg-telugu-v1.json"
OUTPUT = WORKSPACE / "03_clean" / "gutenberg-ebooks-candidate-v1"


def load_sources(catalog, checksums, raw_dir):
    recorded = {}
    for line in checksums.read_text(encoding="utf-8-sig").splitlines():
        digest, separator, old_path = line.partition("  ")
        name = Path(old_path).name
        if not separator or len(digest) != 64 or name in recorded:
            raise ValueError(f"Malformed or duplicate checksum: {old_path}")
        recorded[name] = digest.lower()
    files = catalog["extraction"]["file_stats"]
    if len(files) != len(recorded):
        raise ValueError("Catalog and checksum file counts differ")
    rows = []
    for item in files:
        name = item["filename"]
        if Path(name).name != name or name not in recorded:
            raise ValueError(f"Missing or unsafe source filename: {name}")
        rows.append({
            "book_id": Path(name).stem, "title": item["title"], "source_url": item["source_url"],
            "path": str(raw_dir / name), "sha256": recorded.pop(name),
        })
    if recorded or len({row["book_id"] for row in rows}) != len(rows):
        raise ValueError("Unmatched checksum records or duplicate book IDs")
    return rows


def prepare(rows, extracted, output_dir, expected_rows, catalog):
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_dir}")
    stage = Path(tempfile.mkdtemp(prefix=output_dir.name + ".building-", dir=output_dir.parent))
    print(f"Writing candidate to {stage}", flush=True)
    extracted_hash = sha256_file(extracted)
    seen = set()
    counts = Counter()
    books = []
    with extracted.open(encoding="utf-8", newline="") as previous, \
            (stage / "passages.jsonl").open("x", encoding="utf-8", newline="\n") as accepted, \
            (stage / "review.jsonl").open("x", encoding="utf-8", newline="\n") as review:
        for row in rows:
            source = Path(row["path"])
            if sha256_file(source) != row["sha256"]:
                raise ValueError(f"Source checksum mismatch: {source}")
            book_counts = Counter()
            for source_line, raw_line in enumerate(extract_epub(source).splitlines(), 1):
                line = unicodedata.normalize("NFC", raw_line.strip())
                if not line:
                    book_counts["empty_or_whitespace"] += 1
                    continue
                if len(line) < 20:
                    book_counts["short"] += 1
                    continue
                fingerprint = hashlib.sha1(line.encode("utf-8")).digest()
                if fingerprint in seen:
                    book_counts["exact_duplicates"] += 1
                    continue
                seen.add(fingerprint)
                original_line = previous.readline()
                if not original_line or original_line.rstrip("\r\n") != line:
                    raise ValueError(f"Existing extraction differs at retained record {counts['input_rows'] + 1}")
                flags = quality_flags(line.encode("utf-8"))
                record = {
                    "book_id": row["book_id"], "source_text_line": source_line,
                    "extracted_shard": extracted.name, "extracted_line": counts["input_rows"] + 1,
                    "text": line, "quality_flags": flags,
                }
                (review if flags else accepted).write(json.dumps(record, ensure_ascii=False) + "\n")
                counts["input_rows"] += 1
                counts["review_rows" if flags else "kept_rows"] += 1
                counts.update(flags)
                book_counts["extracted_rows"] += 1
            if sha256_file(source) != row["sha256"]:
                raise ValueError(f"Source changed while processing: {source}")
            books.append({**row, "counts": dict(book_counts)})
            print(f"Book {row['book_id']}: {book_counts['extracted_rows']:,} lines", flush=True)
        if previous.readline():
            raise ValueError("Existing extraction contains additional lines")
    if counts["input_rows"] != expected_rows or counts["input_rows"] != counts["kept_rows"] + counts["review_rows"]:
        raise ValueError("Extracted row counts do not reconcile")
    if sha256_file(extracted) != extracted_hash:
        raise ValueError("Extracted input changed during processing")
    manifest = {
        "source_id": "project-gutenberg-telugu",
        "status": "candidate-pending-quality-and-rights-review",
        "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "catalog": str(catalog), "catalog_sha256": sha256_file(catalog),
        "extracted_input": str(extracted), "extracted_input_sha256": extracted_hash,
        "preparation_script": str(Path(__file__).resolve()),
        "preparation_script_sha256": sha256_file(Path(__file__)),
        "counts": dict(counts), "books": books,
        "outputs": {name: {"sha256": sha256_file(stage / name)}
                    for name in ("passages.jsonl", "review.jsonl")},
        "processing": [
            "Verify each original EPUB against the historical source checksums.",
            "Reconstruct prior filtering and deduplication and compare every line to the extracted shard.",
            "Recover the source book and reconstructed text-line position for each record.",
            "Separate automatically flagged text for review without modifying the inputs.",
        ],
        "limitations": [
            "US availability or public-domain status does not establish rights in other jurisdictions.",
            "The old extraction may omit short lines, exact duplicates, images and content missing from EPUB text.",
            "Source text positions refer to reconstructed EPUB text, not page numbers.",
            "The old extractor decodes invalid UTF-8 with replacement; affected records need review.",
            "Per-work, edition and jurisdiction rights, text quality, attribution, privacy and leakage require review.",
            "Do not use for training until quality, rights, privacy and split reviews are complete.",
        ],
    }
    (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    stage.rename(output_dir)
    return manifest


def main():
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    if catalog["source_id"] != "project-gutenberg-telugu" or catalog["rights_status"] != "approved":
        raise ValueError("Unexpected Gutenberg catalog source or rights status")
    if catalog["extraction"]["shard_count"] != 1:
        raise ValueError("Unexpected Gutenberg extraction shard count")
    sources = load_sources(catalog, CHECKSUMS, RAW)
    if len(sources) != catalog["extraction"]["existing_files"]:
        raise ValueError("Source count does not match the catalog")
    prepare(sources, EXTRACTED, OUTPUT, catalog["extraction"]["kept_lines"], CATALOG)


if __name__ == "__main__":
    main()
