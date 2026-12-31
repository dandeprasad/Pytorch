"""Reconstruct source-book provenance for the extracted Wikisource ebook lines."""

import csv
import hashlib
import json
import tempfile
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from prepare_indiccorpv2_candidate import quality_flags, sha256_file
from process_wikisource_epubs import extract_epub


WORKSPACE = Path(r"E:\TeluguLLM")
RAW = WORKSPACE / "01_raw" / "text" / "ebooks" / "Telugu_Ebooks" / "Telugu_Wikisource"
EXTRACTED = WORKSPACE / "02_extracted" / "ebooks" / "telugu-wikisource" / "shards" / "shard-00000.txt"
CHECKSUMS = WORKSPACE / "checks" / "telugu-wikisource.sha256"
CATALOG = WORKSPACE / "manifests" / "catalog" / "telugu-wikisource-v1.json"
OUTPUT = WORKSPACE / "03_clean" / "wikisource-ebooks-candidate-v1"


def load_sources(raw_dir, checksum_file):
    with (raw_dir / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row["status"] == "downloaded" and row["license_categories"].strip()]
    recorded = {}
    for line in checksum_file.read_text(encoding="utf-8-sig").splitlines():
        digest, separator, old_path = line.partition("  ")
        name = Path(old_path).name
        if not separator or len(digest) != 64 or name in recorded:
            raise ValueError(f"Malformed or duplicate checksum: {old_path}")
        recorded[name] = digest.lower()
    if len(recorded) != len(rows) or len({row["pageid"] for row in rows}) != len(rows):
        raise ValueError("Source manifest and checksum counts or page IDs do not match")
    for row in rows:
        name = row["file"]
        if Path(name).name != name or name not in recorded:
            raise ValueError(f"Missing or unsafe source filename: {name}")
        license_name = row["license_categories"].strip()
        if license_name not in {"CC-Zero", "PD India", "PD-old", "PD-old-100-1996",
                                "PD-old-60-1923", "PD-old-70", "PD-old-80-1923"}:
            raise ValueError(f"Unexpected license category: {license_name}")
        row["sha256"] = recorded[name]
    return rows


def prepare(rows, raw_dir, extracted, output_dir, expected_rows, catalog):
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
            source = raw_dir / row["file"]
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
                    "page_id": row["pageid"], "source_text_line": source_line,
                    "extracted_shard": extracted.name, "extracted_line": counts["input_rows"] + 1,
                    "text": line, "quality_flags": flags,
                }
                stream = review if flags else accepted
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                counts["input_rows"] += 1
                counts["review_rows" if flags else "kept_rows"] += 1
                counts.update(flags)
                book_counts["extracted_rows"] += 1
            if sha256_file(source) != row["sha256"]:
                raise ValueError(f"Source changed while processing: {source}")
            books.append({
                "page_id": row["pageid"], "title": row["title"], "source_url": row["source"],
                "license_category": row["license_categories"], "source_file": str(source),
                "source_sha256": row["sha256"], "counts": dict(book_counts),
            })
            print(f"Page {row['pageid']}: {book_counts['extracted_rows']:,} extracted lines", flush=True)
        if previous.readline():
            raise ValueError("Existing extraction contains additional lines")
    if counts["input_rows"] != expected_rows or counts["input_rows"] != counts["kept_rows"] + counts["review_rows"]:
        raise ValueError("Extracted row counts do not reconcile")
    if sha256_file(extracted) != extracted_hash:
        raise ValueError("Extracted input changed during processing")
    outputs = {}
    for name in ("passages.jsonl", "review.jsonl"):
        outputs[name] = {"sha256": sha256_file(stage / name)}
    manifest = {
        "source_id": "telugu-wikisource",
        "status": "candidate-pending-quality-and-rights-review",
        "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "catalog": str(catalog), "catalog_sha256": sha256_file(catalog),
        "source_manifest": str(raw_dir / "manifest.csv"),
        "source_manifest_sha256": sha256_file(raw_dir / "manifest.csv"),
        "extracted_input": str(extracted), "extracted_input_sha256": extracted_hash,
        "preparation_script": str(Path(__file__).resolve()),
        "preparation_script_sha256": sha256_file(Path(__file__)),
        "counts": dict(counts), "books": books, "outputs": outputs,
        "processing": [
            "Verify each original EPUB against the historical source checksums.",
            "Reconstruct the prior line filtering and deduplication and compare every line to the extracted shard.",
            "Recover the source book and reconstructed text-line position for each record.",
            "Separate automatically flagged text for review without modifying the inputs.",
        ],
        "limitations": [
            "The old extraction may omit short lines, exact duplicates, images and content missing from EPUB text.",
            "Source text positions refer to reconstructed EPUB text, not PDF pages or exact Wikisource revisions.",
            "The old extractor decodes invalid UTF-8 with replacement; affected records need review.",
            "Per-work, edition and jurisdiction rights, OCR/text quality, attribution, privacy and leakage require review.",
            "Do not use for training until quality, rights, privacy and split reviews are complete.",
        ],
    }
    (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    stage.rename(output_dir)
    return manifest


def main():
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    if catalog["source_id"] != "telugu-wikisource" or catalog["rights_status"] != "approved":
        raise ValueError("Unexpected Wikisource catalog source or rights status")
    if catalog["extraction"]["shard_count"] != 1:
        raise ValueError("Unexpected Wikisource extraction shard count")
    sources = load_sources(RAW, CHECKSUMS)
    if len(sources) != catalog["extraction"]["existing_files"]:
        raise ValueError("Source count does not match the catalog")
    prepare(sources, RAW, EXTRACTED, OUTPUT, catalog["extraction"]["kept_lines"], CATALOG)


if __name__ == "__main__":
    main()
