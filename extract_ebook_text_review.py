from __future__ import annotations

import csv
import hashlib
import html
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Iterator

import pymupdf


WORKSPACE = Path(r"E:\TeluguLLM")
PUSTAKA_ROOT = Path(r"E:\Telugu_Ebooks\Pustaka_Nidhi")
IA_ROOT = Path(r"E:\Telugu_Ebooks\IA_Public_Licensed_Full")
OUTPUT_ROOT = WORKSPACE / "02_extracted" / "ebooks" / "local-review-extraction"
IA_CATALOG = WORKSPACE / "manifests" / "catalog" / "internet-archive-public-licensed-v1.json"
IA_CHECKSUMS = WORKSPACE / "checks" / "internet-archive-public-licensed.sha256"
IA_DOWNLOADS = IA_ROOT / "additional_books" / "download-manifest.csv"
PUSTAKA_DATABASE = PUSTAKA_ROOT / "progress.sqlite"
LICENSE = re.compile(
    r"^https?://creativecommons\.org/(?:publicdomain/(?:mark|zero)/1\.0/|licenses/by(?:-sa)?/\d+(?:\.\d+)?/)$",
    re.IGNORECASE,
)


def file_hashes(path: Path) -> tuple[str, str]:
    sha256 = hashlib.sha256()
    md5 = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha256.update(chunk)
            md5.update(chunk)
    return sha256.hexdigest(), md5.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_line(record: dict[str, Any]) -> str:
    return (
        json.dumps(record, ensure_ascii=False)
        .replace("\u0085", "\\u0085")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def valid_license(value: str) -> bool:
    return bool(LICENSE.fullmatch(value.strip()))


def safe_name(identifier: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", identifier).strip("._")
    return name or hashlib.sha256(identifier.encode("utf-8")).hexdigest()[:20]


def read_ia_checksums() -> dict[str, str]:
    result = {}
    with IA_CHECKSUMS.open("r", encoding="utf-8") as stream:
        for raw in stream:
            row = raw.rstrip("\r\n")
            if not row:
                continue
            checksum, path = row.split("  ", 1)
            result[path] = checksum.lower()
    return result


def pustaka_sources() -> list[dict[str, Any]]:
    with sqlite3.connect( f"file:{PUSTAKA_DATABASE.as_posix()}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            "SELECT id, title, status, detail, license FROM items "
            "WHERE status IN ('downloaded', 'complete') ORDER BY id"
        ).fetchall()

    books = []
    for row in rows:
        item = dict(row)
        path = PUSTAKA_ROOT / "downloads" / f"{item['id']}.pdf"
        if not valid_license(item["license"] or ""):
            raise ValueError(f"Unrecognized or missing Pustaka license for {item['id']}")
        if not path.is_file():
            raise FileNotFoundError(f"Downloaded Pustaka file is missing: {path}")
        books.append({
            "collection": "Pustaka Nidhi",
            "identifier": item["id"],
            "title": item["title"],
            "source_path": str(path),
            "license_url": item["license"],
            "recorded_source_filename": item["detail"],
            "rights_review_status": "license recorded; item and jurisdiction review pending",
            "source_format": "PDF",
            "provenance": "one-based PDF page number",
            "kind": "pdf",
            "output_relative": str(Path("pustaka-nidhi") / f"{safe_name(item['id'])}.jsonl"),
        })

    actual_ids = {path.stem for path in (PUSTAKA_ROOT / "downloads").glob("*.pdf")}
    recorded_ids = {book["identifier"] for book in books}
    if actual_ids != recorded_ids:
        raise ValueError(
            "Pustaka PDF files do not match downloaded/complete database entries: "
            f"{len(actual_ids - recorded_ids)} unrecorded, "
            f"{len(recorded_ids - actual_ids)} missing"
        )
    return books


def ia_download_sources() -> list[dict[str, Any]]:
    books = []
    with IA_DOWNLOADS.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["status"] not in ("downloaded", "existing-verified"):
                continue
            path = Path(row["local_path"])
            if not valid_license(row["license_url"]):
                raise ValueError(f"Unrecognized or missing Archive license for {row['identifier']}")
            if not path.is_file():
                raise FileNotFoundError(f"Verified Archive file is missing: {path}")
            if path.suffix.lower() != ".pdf":
                raise ValueError(f"Unexpected Archive file format: {path}")
            books.append({
                "collection": "Internet Archive additional books",
                "identifier": row["identifier"],
                "title": row["title"],
                "source_path": str(path),
                "source_url": row["source_url"],
                "license_url": row["license_url"],
                "recorded_source_filename": row["archive_filename"],
                "recorded_status": row["status"],
                "expected_bytes": int(row["expected_bytes"]) if row["expected_bytes"] else None,
                "expected_md5": row["expected_md5"].lower(),
                "rights_review_status": row["rights_status"],
                "source_format": "PDF",
                "provenance": "one-based PDF page number",
                "kind": "pdf",
                "output_relative": str(
                    Path("internet-archive-pdf") / f"{safe_name(row['identifier'])}.jsonl"
                ),
            })
    return books


def ia_ocr_sources() -> list[dict[str, Any]]:
    catalog = json.loads(IA_CATALOG.read_text(encoding="utf-8"))
    checksums = read_ia_checksums()
    books = []
    for index, item in enumerate(catalog["extraction"]["file_stats"], start=1):
        path = Path(item["file"])
        if not path.is_file():
            raise FileNotFoundError(f"Archive OCR text file is missing: {path}")
        expected = checksums.get(str(path))
        if not expected:
            raise ValueError(f"Archive OCR file has no recorded checksum: {path}")
        books.append({
            "collection": "Internet Archive existing OCR text",
            "identifier": item["identifier"],
            "title": item["title"],
            "source_path": str(path),
            "license_url": item["license_url"],
            "expected_sha256": expected,
            "rights_review_status": "item and jurisdiction review pending",
            "source_format": "UTF-8 OCR text",
            "provenance": "one-based physical source line; page boundaries unavailable",
            "kind": "text",
            "output_relative": str(
                Path("internet-archive-ocr")
                / f"{safe_name(item['identifier'])}__{index:04d}.jsonl"
            ),
        })
    return books


def page_records(book: dict[str, Any], doc: pymupdf.Document) -> Iterator[dict[str, Any]]:
    for page_number, page in enumerate(doc, start=1):
        text = page.get_text()
        if text.strip():
            yield {
                "source_id": book["identifier"],
                "page_number": page_number,
                "text": text,
            }


def extract_pdf(book: dict[str, Any], output: Path) -> dict[str, Any]:
    path = Path(book["source_path"])
    sha256, md5 = file_hashes(path)
    if book.get("expected_bytes") is not None and path.stat().st_size != book["expected_bytes"]:
        raise ValueError("File size differs from the download manifest")
    if book.get("expected_md5") and md5 != book["expected_md5"]:
        raise ValueError("MD5 differs from the download manifest")

    temp = output.with_suffix(output.suffix + ".partial")
    page_count = 0
    text_pages = 0
    characters = 0
    with pymupdf.open(path) as doc, temp.open("x", encoding="utf-8", newline="\n") as stream:
        page_count = len(doc)
        for record in page_records(book, doc):
            stream.write(json_line(record) + "\n")
            text_pages += 1
            characters += len(record["text"])
    if text_pages == 0:
        temp.unlink()
        return {
            "source_sha256": sha256,
            "source_bytes": path.stat().st_size,
            "page_count": page_count,
            "pages_with_text": 0,
            "empty_or_image_only_pages": page_count,
            "text_characters": 0,
            "extraction_status": (
                "empty-document; zero pages"
                if page_count == 0
                else "no-extractable-text; OCR not run"
            ),
            "output_path": None,
            "output_sha256": None,
        }
    temp.replace(output)
    return {
        "source_sha256": sha256,
        "source_bytes": path.stat().st_size,
        "page_count": page_count,
        "pages_with_text": text_pages,
        "empty_or_image_only_pages": page_count - text_pages,
        "text_characters": characters,
        "extraction_status": "extracted",
        "output_path": str(output),
        "output_sha256": file_hashes(output)[0],
    }


def extract_text(book: dict[str, Any], output: Path) -> dict[str, Any]:
    path = Path(book["source_path"])
    sha256, _ = file_hashes(path)
    if sha256 != book["expected_sha256"]:
        raise ValueError("SHA-256 differs from the existing Archive checksum file")

    temp = output.with_suffix(output.suffix + ".partial")
    line_count = 0
    characters = 0
    with path.open("r", encoding="utf-8", errors="strict", newline="") as source, temp.open(
        "x", encoding="utf-8", newline="\n"
    ) as target:
        for line_number, text in enumerate(source, start=1):
            target.write(json_line({
                "source_id": book["identifier"],
                "source_line": line_number,
                "text": text,
            }) + "\n")
            line_count += 1
            characters += len(text)
    temp.replace(output)
    return {
        "source_sha256": sha256,
        "source_bytes": path.stat().st_size,
        "line_count": line_count,
        "text_characters": characters,
        "extraction_status": "extracted",
        "output_path": str(output),
        "output_sha256": file_hashes(output)[0],
    }


def write_run_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    if OUTPUT_ROOT.exists():
        raise FileExistsError(f"Refusing to overwrite extraction output: {OUTPUT_ROOT}")

    books = pustaka_sources() + ia_download_sources() + ia_ocr_sources()
    output_paths = [book["output_relative"] for book in books]
    if len(set(output_paths)) != len(output_paths):
        raise ValueError("Generated output paths are not unique")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
    for folder in ("pustaka-nidhi", "internet-archive-pdf", "internet-archive-ocr"):
        (OUTPUT_ROOT / folder).mkdir()
    manifest_path = OUTPUT_ROOT / "manifest.json"
    manifest: dict[str, Any] = {
        "run_status": "running",
        "created_for": "review-only text extraction; no cleaning or deduplication",
        "training_ready": False,
        "rights_status": "item-level and jurisdictional review remains pending",
        "ocr_performed": False,
        "source_counts": {
            "pustaka_nidhi_pdfs": sum(book["collection"] == "Pustaka Nidhi" for book in books),
            "internet_archive_additional_pdfs": sum(
                book["collection"] == "Internet Archive additional books" for book in books
            ),
            "internet_archive_ocr_text_files": sum(
                book["collection"] == "Internet Archive existing OCR text" for book in books
            ),
        },
        "books_processed": 0,
        "books_with_text": 0,
        "books_without_extractable_text": 0,
        "books_with_zero_pages": 0,
        "books_with_errors": 0,
        "page_count": 0,
        "text_page_count": 0,
        "source_line_count": 0,
        "text_characters": 0,
        "records_file": "books.jsonl",
        "preview_file": "review.html",
        "notes": [
            "Source files were not modified.",
            "PDF pages without text were not OCRed; they are marked in the source record.",
            "Archive OCR text and PDFs with the same identifier are retained separately; no deduplication was performed.",
            "Preserve each exact license URL and its obligations; an Archive or Pustaka status does not establish jurisdictional clearance.",
        ],
    }
    write_run_manifest(manifest_path, manifest)

    book_records = []
    with (OUTPUT_ROOT / "books.jsonl").open("x", encoding="utf-8", newline="\n") as index:
        for position, book in enumerate(books, start=1):
            output = OUTPUT_ROOT / book["output_relative"]
            record = dict(book)
            try:
                result = extract_text(book, output) if book["kind"] == "text" else extract_pdf(book, output)
                record.update(result)
                if result["extraction_status"] == "extracted":
                    manifest["books_with_text"] += 1
                elif result["extraction_status"] == "empty-document; zero pages":
                    manifest["books_without_extractable_text"] += 1
                    manifest["books_with_zero_pages"] += 1
                else:
                    manifest["books_without_extractable_text"] += 1
                manifest["page_count"] += result.get("page_count", 0)
                manifest["text_page_count"] += result.get("pages_with_text", 0)
                manifest["source_line_count"] += result.get("line_count", 0)
                manifest["text_characters"] += result["text_characters"]
            except (OSError, RuntimeError, ValueError, pymupdf.FileDataError) as error:
                partial = output.with_suffix(output.suffix + ".partial")
                if partial.exists():
                    partial.unlink()
                record.update({
                    "extraction_status": "error",
                    "error": f"{type(error).__name__}: {error}",
                    "output_path": None,
                })
                manifest["books_with_errors"] += 1
                print(
                    f"ERROR {position}/{len(books)} {book['collection']} "
                    f"{book['identifier']}: {error}",
                    file=sys.stderr,
                    flush=True,
                )
            index.write(json_line(record) + "\n")
            index.flush()
            book_records.append(record)
            manifest["books_processed"] = position
            if position % 25 == 0 or position == len(books):
                write_run_manifest(manifest_path, manifest)
                print(
                    f"{position}/{len(books)} books; "
                    f"{manifest['books_with_text']} extracted; "
                    f"{manifest['books_without_extractable_text']} no-text; "
                    f"{manifest['books_with_errors']} errors",
                    flush=True,
                )

    manifest["run_status"] = (
        "complete_with_errors" if manifest["books_with_errors"] else "complete"
    )
    manifest["books_index_sha256"] = file_hashes(OUTPUT_ROOT / "books.jsonl")[0]
    write_run_manifest(manifest_path, manifest)
    rows = []
    for record in book_records:
        rows.append(
            "<tr><td>"
            + html.escape(record["collection"])
            + "</td><td>"
            + html.escape(record["title"] or "")
            + "</td><td>"
            + html.escape(record["identifier"])
            + "</td><td>"
            + html.escape(record.get("extraction_status", ""))
            + "</td><td>"
            + str(record.get("page_count", record.get("line_count", "")))
            + "</td><td>"
            + str(record.get("text_characters", ""))
            + "</td><td>"
            + html.escape(record["license_url"])
            + "</td></tr>"
        )
    page = (
        "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        "<title>Local ebook extraction review</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:2rem}table{border-collapse:collapse}"
        "th,td{border:1px solid #bbb;padding:.4rem;text-align:left}th{position:sticky;top:0;background:#eee}"
        "td:nth-child(2){max-width:24rem}td{overflow-wrap:anywhere}</style>"
        "<h1>Local ebook extraction review</h1>"
        "<p>Review-only; no cleaning, deduplication, or OCR. Rights review remains pending. "
        "See manifest.json and books.jsonl for provenance and checksums.</p><table><thead><tr>"
        "<th>Collection</th><th>Title</th><th>Identifier</th><th>Status</th>"
        "<th>Pages / lines</th><th>Extracted characters</th><th>License URL</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></html>"
    )
    (OUTPUT_ROOT / "review.html").write_text(page, encoding="utf-8")
    return 0 if manifest["books_with_errors"] == 0 else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, sqlite3.Error, ValueError, KeyError) as error:
        print(f"Fatal error: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from error
