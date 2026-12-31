"""Resume ebook OCR through 93% and process the remaining pages in two databases."""

import concurrent.futures
import hashlib
import json
import math
import msvcrt
import os
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

import pymupdf

import ocr_no_text_books as job


ORIGINAL_ROOT = job.ROOT
ORIGINAL_DB = ORIGINAL_ROOT / "ocr.sqlite"
ROOT = ORIGINAL_ROOT.parent / "telugu-ocr-parallel"
WORKERS = 2


def immutable_books(db):
    return [dict(row) for row in db.execute(
        "SELECT id,collection,identifier,source_path,source_sha256,page_count,source_metadata_json "
        "FROM books ORDER BY id"
    )]


def book_fingerprint(books):
    return hashlib.sha256(json.dumps(books, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def split_books(books):
    total = sum(book["page_count"] for book in books)
    if not books or total <= 0 or any(book["page_count"] <= 0 for book in books):
        raise ValueError("Invalid ebook page counts")
    cutoff = math.ceil(total * 93 / 100)
    consumed = 0
    prefix = []
    suffix = []
    for book in books:
        size = book["page_count"]
        prefix_pages = max(0, min(size, cutoff - consumed))
        if prefix_pages:
            prefix.append({"id": book["id"], "first": 1, "last": prefix_pages})
        if prefix_pages < size:
            suffix.append({"id": book["id"], "first": prefix_pages + 1, "last": size})
        consumed += size
    batches = [[] for _ in range(WORKERS)]
    sizes = [0] * WORKERS
    for item in sorted(suffix, key=lambda x: x["last"] - x["first"] + 1, reverse=True):
        index = min(range(WORKERS), key=lambda i: sizes[i])
        batches[index].append(item)
        sizes[index] += item["last"] - item["first"] + 1
    return cutoff, prefix, batches


def validate_environment(db):
    version = subprocess.run(
        [str(job.TESSERACT), "--version"], capture_output=True, check=True
    ).stdout.decode("utf-8", errors="strict").splitlines()[0]
    expected = {
        "input_index": str(job.INDEX),
        "input_index_sha256": job.file_sha256(job.INDEX),
        "tesseract": version,
        "tesseract_sha256": job.file_sha256(job.TESSERACT),
        "model_path": str(job.MODEL),
        "model_sha256": job.file_sha256(job.MODEL),
        "language": "tel",
        "page_segmentation_mode": 3,
        "render_width_pixels": job.PAGE_WIDTH,
        "render_max_height_pixels": job.MAX_RENDER_HEIGHT,
        "pymupdf_version": pymupdf.VersionBind,
        "script_sha256": job.file_sha256(Path(job.__file__)),
        "status": "review-only",
    }
    job.validate_metadata(db, expected)
    return expected


def create_ledger(db, config):
    books = immutable_books(db)
    cutoff, prefix, batches = split_books(books)
    for batch in batches:
        for item in batch:
            book = db.execute("SELECT status FROM books WHERE id=?", (item["id"],)).fetchone()
            if book["status"] not in ("pending", "running"):
                raise ValueError(f"Suffix book {item['id']} is already processed")
            count = db.execute(
                "SELECT COUNT(*) FROM pages WHERE book_id=? AND page_number BETWEEN ? AND ?",
                (item["id"], item["first"], item["last"]),
            ).fetchone()[0]
            if count:
                raise ValueError(f"Suffix book {item['id']} already has processed pages")
    return {
        "status": "review-only",
        "training_ready": False,
        "original_database": str(ORIGINAL_DB),
        "original_books_sha256": book_fingerprint(books),
        "original_config": config,
        "launcher_sha256": job.file_sha256(Path(__file__)),
        "cutoff_page": cutoff,
        "total_pages": sum(book["page_count"] for book in books),
        "prefix": prefix,
        "batches": batches,
    }


def process_partial(db, book, first, last):
    book_id = book["id"]
    path = Path(book["source_path"])
    db.execute("UPDATE books SET status='running',error=NULL,updated_at=? WHERE id=?", (job.now(), book_id))
    db.commit()
    try:
        if job.file_sha256(path) != book["source_sha256"]:
            raise ValueError("Source SHA-256 differs from the indexed original")
        with pymupdf.open(path) as document:
            if len(document) != book["page_count"]:
                raise ValueError("PDF page count differs from the indexed original")
            completed = {row[0] for row in db.execute(
                "SELECT page_number FROM pages WHERE book_id=?", (book_id,)
            )}
            if any(number < first or number > last for number in completed):
                raise ValueError("Database contains pages outside this assigned range")
            for number in range(first, last + 1):
                if number in completed:
                    continue
                image_hash = None
                try:
                    page = document[number - 1]
                    scale = job.PAGE_WIDTH / page.rect.width
                    if page.rect.height * scale > job.MAX_RENDER_HEIGHT:
                        raise ValueError("Page exceeds the render height safety limit")
                    image = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).tobytes("png")
                    image_hash = hashlib.sha256(image).hexdigest()
                    text, text_hash, stderr = job.run_ocr(image)
                    status = "text" if text.strip() else "empty"
                    error = None
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                    status, text, text_hash, stderr = "error", None, None, None
                    error = f"{type(exc).__name__}: {exc}"
                    print(f"PAGE ERROR {book['identifier']} page {number}: {error}", flush=True)
                db.execute(
                    "INSERT INTO pages (book_id,page_number,status,text,text_sha256,image_sha256,"
                    "ocr_stderr,error,completed_at) VALUES (?,?,?,?,?,?,?,?,?)",
                    (book_id, number, status, text, text_hash, image_hash, stderr, error, job.now()),
                )
                db.commit()
                if number % 25 == 0 or number == last:
                    print(f"{book['identifier']}: page {number} (assigned {first}-{last})", flush=True)
        if job.file_sha256(path) != book["source_sha256"]:
            raise ValueError("Source SHA-256 changed during OCR; all pages require review")
        errors = db.execute(
            "SELECT COUNT(*) FROM pages WHERE book_id=? AND status='error'", (book_id,)
        ).fetchone()[0]
        status = "partial_parallel_with_page_errors" if errors else "partial_parallel"
        error = f"{errors} page(s) failed" if errors else None
    except (OSError, RuntimeError, ValueError, pymupdf.FileDataError) as exc:
        status = "error"
        error = f"{type(exc).__name__}: {exc}"
        print(f"BOOK ERROR {book['identifier']}: {error}", flush=True)
    db.execute("UPDATE books SET status=?,error=?,updated_at=? WHERE id=?", (status, error, job.now(), book_id))
    db.commit()
    print(f"BOOK {status}: {book['identifier']} pages {first}-{last}", flush=True)


def check_model(config):
    if job.file_sha256(job.MODEL) != config["model_sha256"]:
        raise ValueError("The Telugu OCR model changed while the job was running")


def process_assignments(db, assignments, config):
    for item in assignments:
        book = db.execute("SELECT * FROM books WHERE id=?", (item["id"],)).fetchone()
        if book is None:
            raise ValueError(f"Missing book {item['id']}")
        if book["status"] not in ("pending", "running"):
            continue
        check_model(config)
        if item["first"] == 1 and item["last"] == book["page_count"]:
            job.process_book(db, book)
        else:
            process_partial(db, book, item["first"], item["last"])
        if job.file_sha256(job.MODEL) != config["model_sha256"]:
            db.execute(
                "UPDATE books SET status='error',error=?,updated_at=? WHERE id=?",
                ("OCR model changed during book processing", job.now(), book["id"]),
            )
            db.commit()
            raise ValueError("The Telugu OCR model changed during book processing")
    if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
        raise RuntimeError("OCR database integrity check failed")


def process_prefix(ledger):
    job.ROOT = ORIGINAL_ROOT
    with closing(sqlite3.connect(ORIGINAL_DB, timeout=30)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        process_assignments(db, ledger["prefix"], ledger["original_config"])
        job.write_progress(db, "split_prefix_finished")
        return dict(db.execute("SELECT status,COUNT(*) FROM books GROUP BY status"))


def prepare_batch(db, items, source_books, ledger):
    metadata = {
        "original_config": ledger["original_config"],
        "original_books_sha256": ledger["original_books_sha256"],
        "assignments": items,
    }
    stored = dict(db.execute("SELECT key,value FROM metadata")) if db.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='metadata'"
    ).fetchone()[0] else None
    if stored is None:
        selected = [source_books[item["id"]] for item in items]
        job.initialize(db, [json.loads(book["source_metadata_json"]) for book in selected], metadata)
        # Preserve original IDs so the ledger maps every page unambiguously.
        for book in selected:
            db.execute("UPDATE books SET id=? WHERE source_path=?", (book["id"] + 1000000, book["source_path"]))
        db.execute("UPDATE books SET id=id-1000000")
        db.commit()
    else:
        job.validate_metadata(db, metadata)
    actual = immutable_books(db)
    expected = sorted((source_books[item["id"]] for item in items), key=lambda b: b["id"])
    if actual != expected:
        raise ValueError("Saved batch membership or source provenance differs from ledger")


def process_batch(index, ledger, source_books):
    job.ROOT = ROOT / f"batch-{index + 1:02d}"
    job.ROOT.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(job.ROOT / "ocr.sqlite", timeout=30)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        prepare_batch(db, ledger["batches"][index], source_books, ledger)
        process_assignments(db, ledger["batches"][index], ledger["original_config"])
        job.write_progress(db, "batch_finished")
        return dict(db.execute("SELECT status,COUNT(*) FROM books GROUP BY status"))


def main():
    if not ORIGINAL_DB.is_file():
        raise FileNotFoundError("Original ebook OCR database is unavailable")
    with (ORIGINAL_ROOT / "job.lock").open("a+b") as lock:
        if lock.seek(0, os.SEEK_END) == 0:
            raise RuntimeError("Existing ebook job lock is empty")
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Another ebook OCR scheduler holds the job lock") from exc
        ROOT.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(ORIGINAL_DB, timeout=30)) as db:
            db.row_factory = sqlite3.Row
            if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise RuntimeError("Original ebook database failed integrity check")
            config = validate_environment(db)
            books = immutable_books(db)
            ledger_path = ROOT / "ledger.json"
            if ledger_path.exists():
                ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
                if (ledger["original_config"] != config
                        or ledger["original_books_sha256"] != book_fingerprint(books)
                        or ledger["launcher_sha256"] != job.file_sha256(Path(__file__))):
                    raise ValueError("Original ebook provenance or parallel launcher changed")
            else:
                if any(ROOT.iterdir()):
                    raise FileExistsError("Parallel output exists without a ledger; inspect before retrying")
                ledger = create_ledger(db, config)
                temporary = ROOT / "ledger.json.tmp"
                with temporary.open("x", encoding="utf-8") as stream:
                    json.dump(ledger, stream, ensure_ascii=False, indent=2)
                    stream.write("\n")
                temporary.replace(ledger_path)
        (ROOT / "README.txt").write_text(
            "Review-only ebook OCR; not training-ready. Rights and quality review remain pending.\n"
            "ledger.json assigns the first 93% of ordered pages to the original database and "
            "the last 7% to two separate batch databases. The boundary book is split by page.\n"
            "Combine by original book ID and page number; partial_parallel means only the "
            "assigned range is complete, not the entire book. Source and page errors need review.\n"
            "Do not run the old ebook resume command: it would duplicate the suffix. "
            "Resume only this scheduler, with unchanged scripts and dependencies:\n"
            "$env:PYTHONPATH='E:\\TeluguLLM\\tools\\pdf-extraction-venv\\Lib\\site-packages'; "
            "& 'D:\\Installations\\python.exe' 'C:\\Users\\dande\\Pytorch\\run_ebook_parallel_ocr.py'\n",
            encoding="utf-8",
        )
        (ORIGINAL_ROOT / "README.txt").write_text(
            "Local Telugu OCR job: review-only; not training-ready.\n"
            "This job was split at page level. Do not use the former ebook resume command; "
            "it can duplicate pages assigned to the parallel databases.\n"
            f"See {ROOT / 'README.txt'} and ledger.json for resume instructions and provenance.\n"
            "Source licenses remain in books.source_metadata_json; item and jurisdiction "
            "rights and OCR quality review remain pending.\n",
            encoding="utf-8",
        )
        print(f"Starting ebook split at page {ledger['cutoff_page']}/{ledger['total_pages']}", flush=True)
        by_id = {book["id"]: book for book in books}
        with concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS + 1) as pool:
            futures = {pool.submit(process_prefix, ledger): "prefix"}
            futures.update({pool.submit(process_batch, i, ledger, by_id): f"batch-{i+1:02d}"
                            for i in range(WORKERS)})
            results = {}
            for future in concurrent.futures.as_completed(futures):
                name = futures[future]
                try:
                    results[name] = future.result()
                except (OSError, sqlite3.Error, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                    results[name] = {"task_error": 1}
                    print(f"TASK ERROR {name}: {type(error).__name__}: {error}", flush=True)
                print(f"FINISHED {name}: {results[name]}", flush=True)
        failures = ("error", "complete_with_page_errors", "partial_parallel_with_page_errors", "task_error")
        return 1 if any(any(result.get(status, 0) for status in failures) for result in results.values()) else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, sqlite3.Error, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"FATAL: {type(error).__name__}: {error}", flush=True)
        raise SystemExit(1) from error
