"""Resumable, review-only OCR for locally indexed PDFs with no extracted text."""

from __future__ import annotations

import argparse
import hashlib
import json
import msvcrt
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pymupdf


ROOT = Path(r"E:\TeluguLLM\02_extracted\ebooks\telugu-ocr-bulk")
INDEX = Path(r"E:\TeluguLLM\02_extracted\ebooks\local-review-extraction\books.jsonl")
TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
TESSDATA = Path(r"E:\TeluguLLM\tools\tesseract-telugu\tessdata")
MODEL = TESSDATA / "tel.traineddata"
PAGE_WIDTH = 1800
MAX_RENDER_HEIGHT = 7200
OCR_TIMEOUT_SECONDS = 180


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def candidates(index: Path) -> list[dict]:
    with index.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    books = [
        row for row in records
        if row.get("extraction_status") == "no-extractable-text; OCR not run"
    ]
    if not books or len({row["source_path"].casefold() for row in books}) != len(books):
        raise ValueError("No matching books, or duplicate source paths in the index")
    for book in books:
        if not book.get("source_sha256") or not book.get("license_url") or book["page_count"] <= 0:
            raise ValueError(f"Incomplete source provenance: {book.get('identifier')}")
    return books


def initialize(db: sqlite3.Connection, books: list[dict], metadata: dict) -> None:
    db.executescript(
        """
        CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE books (
            id INTEGER PRIMARY KEY,
            collection TEXT NOT NULL,
            identifier TEXT NOT NULL,
            source_path TEXT NOT NULL UNIQUE,
            source_sha256 TEXT NOT NULL,
            page_count INTEGER NOT NULL,
            source_metadata_json TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            error TEXT,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE pages (
            book_id INTEGER NOT NULL REFERENCES books(id),
            page_number INTEGER NOT NULL,
            status TEXT NOT NULL,
            text TEXT,
            text_sha256 TEXT,
            image_sha256 TEXT,
            ocr_stderr TEXT,
            error TEXT,
            completed_at TEXT NOT NULL,
            PRIMARY KEY (book_id, page_number)
        );
        """
    )
    db.executemany(
        "INSERT INTO metadata (key,value) VALUES (?,?)",
        [(key, json.dumps(value, ensure_ascii=False)) for key, value in metadata.items()],
    )
    db.executemany(
        "INSERT INTO books "
        "(collection,identifier,source_path,source_sha256,page_count,source_metadata_json,updated_at) "
        "VALUES (?,?,?,?,?,?,?)",
        [
            (
                book["collection"], book["identifier"], book["source_path"],
                book["source_sha256"], book["page_count"],
                json.dumps(book, ensure_ascii=False), now(),
            )
            for book in books
        ],
    )
    db.commit()


def validate_metadata(db: sqlite3.Connection, expected: dict) -> None:
    stored = {key: json.loads(value) for key, value in db.execute("SELECT key,value FROM metadata")}
    for key, value in expected.items():
        if stored.get(key) != value:
            raise ValueError(f"OCR configuration or source index changed: {key}")


def run_ocr(image: bytes) -> tuple[str, str, str]:
    env = os.environ.copy()
    env["OMP_THREAD_LIMIT"] = "2"
    try:
        result = subprocess.run(
            [
                str(TESSERACT), "stdin", "stdout", "--tessdata-dir", str(TESSDATA),
                "-l", "tel", "--psm", "3",
            ],
            input=image,
            capture_output=True,
            check=True,
            timeout=OCR_TIMEOUT_SECONDS,
            env=env,
        )
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Tesseract exited with status {exc.returncode}: {detail}") from exc
    text = result.stdout.decode("utf-8", errors="strict")
    return text, hashlib.sha256(result.stdout).hexdigest(), result.stderr.decode(
        "utf-8", errors="replace"
    ).strip()


def progress(db: sqlite3.Connection, run_status: str, current: dict | None = None) -> dict:
    book_counts = dict(db.execute("SELECT status, COUNT(*) FROM books GROUP BY status"))
    page_counts = dict(db.execute("SELECT status, COUNT(*) FROM pages GROUP BY status"))
    totals = db.execute("SELECT COUNT(*), COALESCE(SUM(page_count),0) FROM books").fetchone()
    return {
        "run_status": run_status,
        "updated_at_utc": now(),
        "training_ready": False,
        "rights_status": "item and jurisdiction review pending",
        "total_books": totals[0],
        "total_pages": totals[1],
        "book_status_counts": book_counts,
        "page_status_counts": page_counts,
        "current": current,
        "database": str(ROOT / "ocr.sqlite"),
    }


def write_progress(db: sqlite3.Connection, run_status: str, current: dict | None = None) -> None:
    data = progress(db, run_status, current)
    target = ROOT / "progress.json"
    temporary = ROOT / "progress.json.tmp"
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)


def process_book(db: sqlite3.Connection, book: sqlite3.Row) -> None:
    book_id = book["id"]
    path = Path(book["source_path"])
    current = {"collection": book["collection"], "identifier": book["identifier"]}
    db.execute("UPDATE books SET status='running',error=NULL,updated_at=? WHERE id=?", (now(), book_id))
    db.commit()
    write_progress(db, "running", current)
    try:
        if file_sha256(path) != book["source_sha256"]:
            raise ValueError("Source SHA-256 differs from the indexed original")
        with pymupdf.open(path) as document:
            if len(document) != book["page_count"]:
                raise ValueError("PDF page count differs from the indexed original")
            completed = {
                row[0] for row in db.execute("SELECT page_number FROM pages WHERE book_id=?", (book_id,))
            }
            for number in range(1, len(document) + 1):
                if number in completed:
                    continue
                image_hash = None
                try:
                    page = document[number - 1]
                    scale = PAGE_WIDTH / page.rect.width
                    if page.rect.height * scale > MAX_RENDER_HEIGHT:
                        raise ValueError("Page exceeds the render height safety limit")
                    image = page.get_pixmap(
                        matrix=pymupdf.Matrix(scale, scale), alpha=False
                    ).tobytes("png")
                    image_hash = hashlib.sha256(image).hexdigest()
                    text, text_hash, stderr = run_ocr(image)
                    status = "text" if text.strip() else "empty"
                    error = None
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                    status, text, text_hash, stderr = "error", None, None, None
                    error = f"{type(exc).__name__}: {exc}"
                    print(f"PAGE ERROR {book['identifier']} page {number}: {error}", flush=True)
                db.execute(
                    "INSERT INTO pages "
                    "(book_id,page_number,status,text,text_sha256,image_sha256,ocr_stderr,error,completed_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (book_id, number, status, text, text_hash, image_hash, stderr, error, now()),
                )
                db.commit()
                if number % 25 == 0 or number == len(document):
                    write_progress(db, "running", {**current, "page_number": number})
                    print(f"{book['identifier']}: page {number}/{len(document)}", flush=True)
        if file_sha256(path) != book["source_sha256"]:
            raise ValueError("Source SHA-256 changed during OCR; all pages require review")
        errors = db.execute(
            "SELECT COUNT(*) FROM pages WHERE book_id=? AND status='error'", (book_id,)
        ).fetchone()[0]
        status = "complete_with_page_errors" if errors else "complete"
        error = f"{errors} page(s) failed" if errors else None
    except (OSError, RuntimeError, ValueError, pymupdf.FileDataError) as exc:
        status = "error"
        error = f"{type(exc).__name__}: {exc}"
        print(f"BOOK ERROR {book['identifier']}: {error}", flush=True)
    db.execute(
        "UPDATE books SET status=?,error=?,updated_at=? WHERE id=?", (status, error, now(), book_id)
    )
    db.commit()
    write_progress(db, "running")
    print(f"BOOK {status}: {book['identifier']}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Resume a previously created OCR job")
    args = parser.parse_args()
    if args.resume:
        if not (ROOT / "ocr.sqlite").is_file():
            raise FileNotFoundError("Cannot resume: OCR database is missing")
    else:
        ROOT.mkdir(parents=True, exist_ok=False)

    with (ROOT / "job.lock").open("a+b") as lock:
        if lock.seek(0, os.SEEK_END) == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Another OCR job holds the job lock") from exc

        books = candidates(INDEX)
        version = subprocess.run(
            [str(TESSERACT), "--version"], capture_output=True, check=True
        ).stdout.decode("utf-8", errors="strict").splitlines()[0]
        metadata = {
            "input_index": str(INDEX),
            "input_index_sha256": file_sha256(INDEX),
            "tesseract": version,
            "tesseract_sha256": file_sha256(TESSERACT),
            "model_path": str(MODEL),
            "model_sha256": file_sha256(MODEL),
            "language": "tel",
            "page_segmentation_mode": 3,
            "render_width_pixels": PAGE_WIDTH,
            "render_max_height_pixels": MAX_RENDER_HEIGHT,
            "pymupdf_version": pymupdf.VersionBind,
            "script_sha256": file_sha256(Path(__file__)),
            "status": "review-only",
        }
        with sqlite3.connect(ROOT / "ocr.sqlite") as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            if args.resume:
                validate_metadata(db, metadata)
            else:
                initialize(db, books, metadata)
                (ROOT / "README.txt").write_text(
                    "Local Telugu OCR job: review-only; not training-ready.\n"
                    "progress.json contains the latest checkpoint and error counts.\n"
                    "ocr.sqlite contains metadata, source books, and per-page text, "
                    "checksums, timestamps, and errors.\n"
                    "Only books marked complete passed source checks before and after OCR. "
                    "Empty pages and failures require separate review.\n"
                    "Source licenses are in books.source_metadata_json; item and "
                    "jurisdiction rights review remains pending.\n"
                    "The script and environment must remain unchanged when resuming.\n"
                    "Resume in PowerShell:\n"
                    "$env:PYTHONPATH='E:\\TeluguLLM\\tools\\pdf-extraction-venv\\Lib\\site-packages'; "
                    "& 'D:\\Installations\\python.exe' 'C:\\Users\\dande\\Pytorch\\ocr_no_text_books.py' --resume\n",
                    encoding="utf-8",
                )
            write_progress(db, "running")
            pending = db.execute(
                "SELECT * FROM books WHERE status IN ('pending','running') ORDER BY id"
            ).fetchall()
            print(f"Starting OCR: {len(pending)} pending/resumable books.", flush=True)
            for book in pending:
                if file_sha256(MODEL) != metadata["model_sha256"]:
                    write_progress(db, "failed")
                    raise ValueError("The Telugu OCR model changed while the job was running")
                process_book(db, book)
                if file_sha256(MODEL) != metadata["model_sha256"]:
                    db.execute(
                        "UPDATE books SET status='error',error=?,updated_at=? WHERE id=?",
                        ("OCR model changed during book processing", now(), book["id"]),
                    )
                    db.commit()
                    write_progress(db, "failed")
                    raise ValueError("The Telugu OCR model changed during book processing")
            errors = db.execute(
                "SELECT COUNT(*) FROM books WHERE status IN ('error','complete_with_page_errors')"
            ).fetchone()[0]
            integrity = db.execute("PRAGMA quick_check").fetchone()[0]
            if integrity != "ok":
                raise RuntimeError(f"OCR database integrity check failed: {integrity}")
            status = "complete_with_errors" if errors else "complete"
            write_progress(db, status)
            print(f"OCR run {status}; {errors} books have errors.", flush=True)
            return 1 if errors else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, sqlite3.Error, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"FATAL: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from error
