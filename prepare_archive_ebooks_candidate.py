"""Recover source-item provenance for the extracted Internet Archive OCR lines."""

import hashlib
import json
import tempfile
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from prepare_indiccorpv2_candidate import quality_flags, sha256_file


WORKSPACE = Path(r"E:\TeluguLLM")
OLD_ROOT = Path(r"E:\Telugu_Ebooks\IA_Public_Licensed_Full")
RAW = WORKSPACE / "01_raw" / "text" / "ebooks" / "Telugu_Ebooks" / "IA_Public_Licensed_Full"
EXTRACTED = WORKSPACE / "02_extracted" / "ebooks" / "internet-archive" / "shards"
CHECKSUMS = WORKSPACE / "checks" / "internet-archive-public-licensed.sha256"
CATALOG = WORKSPACE / "manifests" / "catalog" / "internet-archive-public-licensed-v1.json"
OUTPUT = WORKSPACE / "03_clean" / "internet-archive-ocr-candidate-v1"


def load_sources(catalog, checksums, old_root, raw_dir):
    recorded = {}
    for line in checksums.read_text(encoding="utf-8-sig").splitlines():
        digest, separator, old_path = line.partition("  ")
        if not separator or len(digest) != 64 or old_path in recorded:
            raise ValueError(f"Malformed or duplicate checksum: {old_path}")
        recorded[old_path] = digest.lower()
    files = catalog["extraction"]["file_stats"]
    if len(files) != len(recorded):
        raise ValueError("Catalog and checksum file counts differ")
    rows = []
    for item in files:
        old = item["file"]
        if old not in recorded or "creativecommons.org/publicdomain/" not in item["license_url"]:
            raise ValueError(f"Unregistered or unexpected source license: {old}")
        relative = Path(old).relative_to(old_root)
        if ".." in relative.parts:
            raise ValueError(f"Unsafe historical source path: {old}")
        rows.append({
            "identifier": item["identifier"], "title": item["title"],
            "license_url": item["license_url"], "path": str(raw_dir / relative),
            "sha256": recorded.pop(old),
        })
    if recorded:
        raise ValueError("Unmatched checksum records")
    identities = [(row["identifier"], Path(row["path"]).name) for row in rows]
    if len(set(identities)) != len(identities):
        raise ValueError("Source item and filename do not uniquely identify each input")
    return rows


def extracted_lines(shards):
    for shard in shards:
        with shard.open(encoding="utf-8", newline="") as stream:
            for number, line in enumerate(stream, 1):
                yield shard.name, number, line.rstrip("\r\n")


def prepare(rows, shards, output_dir, expected_rows, catalog):
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_dir}")
    stage = Path(tempfile.mkdtemp(prefix=output_dir.name + ".building-", dir=output_dir.parent))
    print(f"Writing candidate to {stage}", flush=True)
    extracted_hashes = {str(shard): sha256_file(shard) for shard in shards}
    previous = iter(extracted_lines(shards))
    seen = set()
    counts = Counter()
    books = []
    with (stage / "passages.jsonl").open("x", encoding="utf-8", newline="\n") as accepted, \
            (stage / "review.jsonl").open("x", encoding="utf-8", newline="\n") as review:
        for row in rows:
            source = Path(row["path"])
            if sha256_file(source) != row["sha256"]:
                raise ValueError(f"Source checksum mismatch: {source}")
            book_counts = Counter()
            with source.open(encoding="utf-8-sig", errors="replace") as stream:
                for source_line, raw_line in enumerate(stream, 1):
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
                    original = next(previous, None)
                    if original is None or original[2] != line:
                        raise ValueError(f"Existing extraction differs at retained record {counts['input_rows'] + 1}")
                    flags = quality_flags(line.encode("utf-8"))
                    record = {
                        "identifier": row["identifier"], "source_file": source.name,
                        "source_line": source_line, "extracted_shard": original[0],
                        "extracted_line": original[1], "text": line, "quality_flags": flags,
                    }
                    (review if flags else accepted).write(json.dumps(record, ensure_ascii=False) + "\n")
                    counts["input_rows"] += 1
                    counts["review_rows" if flags else "kept_rows"] += 1
                    counts.update(flags)
                    book_counts["extracted_rows"] += 1
            if sha256_file(source) != row["sha256"]:
                raise ValueError(f"Source changed while processing: {source}")
            books.append({**row, "counts": dict(book_counts)})
            print(f"Item {row['identifier']}: {book_counts['extracted_rows']:,} lines", flush=True)
        if next(previous, None) is not None:
            raise ValueError("Existing extraction contains additional lines")
    if counts["input_rows"] != expected_rows or counts["input_rows"] != counts["kept_rows"] + counts["review_rows"]:
        raise ValueError("Extracted row counts do not reconcile")
    if any(sha256_file(Path(path)) != digest for path, digest in extracted_hashes.items()):
        raise ValueError("Extracted input changed during processing")
    manifest = {
        "source_id": "internet-archive-public-licensed",
        "status": "candidate-pending-quality-and-rights-review",
        "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "catalog": str(catalog), "catalog_sha256": sha256_file(catalog),
        "extracted_inputs": extracted_hashes,
        "preparation_script": str(Path(__file__).resolve()),
        "preparation_script_sha256": sha256_file(Path(__file__)),
        "counts": dict(counts), "books": books,
        "outputs": {name: {"sha256": sha256_file(stage / name)}
                    for name in ("passages.jsonl", "review.jsonl")},
        "processing": [
            "Verify each OCR source file against its historical checksum.",
            "Reconstruct prior line filtering and deduplication and compare every line to the extracted shards.",
            "Recover the source item and physical OCR-text line for every retained extraction record.",
            "Separate automatically flagged text for review without modifying the inputs.",
        ],
        "limitations": [
            "The old extraction omits short and duplicate lines, and decodes invalid UTF-8 with replacement.",
            "Source line positions are not PDF page numbers and OCR text can be inaccurate or incomplete.",
            "A Public Domain Mark is not itself a license or proof of rights in every jurisdiction.",
            "Item and edition rights, OCR quality, attribution, privacy and leakage require review.",
            "Do not use for training until quality, rights, privacy and split reviews are complete.",
        ],
    }
    (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    stage.rename(output_dir)
    return manifest


def main():
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    if catalog["source_id"] != "internet-archive-public-licensed" or catalog["rights_status"] != "approved":
        raise ValueError("Unexpected Internet Archive catalog source or rights status")
    count = catalog["extraction"]["shard_count"]
    shards = sorted(EXTRACTED.glob("shard-*.txt"))
    if [p.name for p in shards] != [f"shard-{index:05d}.txt" for index in range(count)]:
        raise ValueError("Extracted shard set does not match the catalog")
    rows = load_sources(catalog, CHECKSUMS, OLD_ROOT, RAW)
    if len(rows) != catalog["extraction"]["text_files"]:
        raise ValueError("Source file count does not match the catalog")
    prepare(rows, shards, OUTPUT, catalog["extraction"]["kept_lines"], CATALOG)


if __name__ == "__main__":
    main()
