"""Local, review-only viewer for the existing ebook and tracker OCR databases."""

import hashlib
import json
import math
import mimetypes
import secrets
import sqlite3
import sys
import threading
import webbrowser
from contextlib import closing
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit


WORKSPACE = Path(r"E:\TeluguLLM")
PDF_PACKAGES = WORKSPACE / "tools" / "pdf-extraction-venv" / "Lib" / "site-packages"
if PDF_PACKAGES.is_dir():
    sys.path.insert(0, str(PDF_PACKAGES))
import pymupdf

HTML = Path(__file__).with_name("ocr-review.html")
ADDRESS = "127.0.0.1"
PORT = 8766
DECISIONS = {"acceptable", "needs_correction", "rejected"}
PDF_LOCK = threading.Lock()


def read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def readonly(path):
    if not path.is_file():
        raise FileNotFoundError(f"OCR database not found: {path}")
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    db.row_factory = sqlite3.Row
    return db


def resolve_source(path, mappings):
    normalized = path.replace("/", "\\")
    for old, new in sorted(mappings, key=lambda pair: len(pair[0]), reverse=True):
        prefix = old.replace("/", "\\").rstrip("\\")
        if normalized.casefold() == prefix.casefold():
            return Path(new)
        if normalized.casefold().startswith(prefix.casefold() + "\\"):
            return Path(new) / normalized[len(prefix) + 1:]
    return Path(path)


def load_mappings(root):
    manifests = root / "manifests"
    initial = read_json(manifests / "source-relocations-2026-12-30.json")
    tracker = read_json(manifests / "collection-tracker-relocation-2026-12-30.json")
    return [(v["old_path"], v["current_path"]) for v in initial["path_prefix_mappings"]] + [
        (tracker["old_path"], tracker["current_path"])
    ]


def render_page(path, number):
    with PDF_LOCK, pymupdf.open(path) as document:
        if document.needs_pass:
            raise ValueError("The PDF requires a password")
        if number < 1 or number > len(document):
            raise ValueError("Page number is outside the source PDF")
        page = document[number - 1]
        width, height = page.rect.width, page.rect.height
        if width <= 0 or height <= 0:
            raise ValueError("The source PDF page has invalid dimensions")
        scale = min(1400 / width, 5600 / height, math.sqrt(8_000_000 / (width * height)))
        return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).tobytes("png")


class Catalog:
    def __init__(self, root):
        self.root = root
        self.mappings = load_mappings(root)
        self.documents = {}
        self.load_ebooks()
        self.load_tracker()

    def load_ebooks(self):
        base = self.root / "02_extracted" / "ebooks"
        ledger = read_json(base / "telugu-ocr-parallel" / "ledger.json")
        original = base / "telugu-ocr-bulk" / "ocr.sqlite"
        with closing(readonly(original)) as db:
            books = {r["id"]: dict(r) for r in db.execute("SELECT * FROM books")}
        assignments = [(original, ledger["prefix"])]
        assignments += [
            (base / "telugu-ocr-parallel" / f"batch-{i:02d}" / "ocr.sqlite", batch)
            for i, batch in enumerate(ledger["batches"], 1)
        ]
        ranges = {book_id: [] for book_id in books}
        for db_path, items in assignments:
            with closing(readonly(db_path)) as db:
                available = {r["id"]: r["source_sha256"] for r in db.execute(
                    "SELECT id,source_sha256 FROM books"
                )}
            for item in items:
                book_id = item["id"]
                if book_id not in books or available.get(book_id) != books[book_id]["source_sha256"]:
                    raise ValueError(f"Ebook split provenance mismatch: {db_path}, book {book_id}")
                ranges[book_id].append((item["first"], item["last"], db_path))
        for book_id, book in books.items():
            parts = sorted(ranges[book_id])
            expected = 1
            for first, last, _ in parts:
                if first != expected or last < first:
                    raise ValueError(f"Ebook split has a gap or overlap: book {book_id}")
                expected = last + 1
            if expected != book["page_count"] + 1:
                raise ValueError(f"Ebook split is incomplete: book {book_id}")
            metadata = json.loads(book["source_metadata_json"])
            key = f"ebook:{book_id}:{book['source_sha256']}"
            self.documents[key] = {
                "id": key, "kind": "Ebooks", "title": metadata.get("title") or book["identifier"],
                "collection": book["collection"], "source_path": book["source_path"],
                "sha256": book["source_sha256"], "expected_pages": book["page_count"],
                "parts": parts, "book_id": book_id,
            }

    def load_tracker(self):
        extracted = self.root / "02_extracted"
        base = extracted / "collection-tracker-parallel-ocr"
        batch_root = extracted / "andhra-parallel-ocr"
        ledger = read_json(batch_root / "ledger.json")
        assigned = {}
        for batch in ledger["batches"]:
            db_path = batch_root / f"andhra-batch-{batch['id']:02d}.sqlite"
            for source in batch["sources"]:
                path = source["path"]
                if path in assigned:
                    raise ValueError(f"Duplicate Andhra split assignment: {path}")
                assigned[path] = (db_path, source["sha256"])
        seen_assigned = set()
        relocation = read_json(self.root / "manifests" / "collection-tracker-relocation-2026-12-30.json")
        original_paths = [
            Path(path) for path in relocation["ocr_databases_and_ledger_sha256"]
            if Path(path).name == "ocr.sqlite" and Path(path).parent.parent == base
        ]
        if not original_paths:
            raise ValueError("Tracker OCR database inventory is empty")
        db_paths = sorted(original_paths) + sorted({entry[0] for entry in assigned.values()})
        seen = set()
        for db_path in db_paths:
            is_batch = db_path.parent == batch_root
            with closing(readonly(db_path)) as db:
                for row in db.execute("SELECT * FROM sources"):
                    source = dict(row)
                    path = source["path"]
                    if not is_batch and path in assigned:
                        continue
                    if is_batch:
                        if assigned.get(path) != (db_path, source["sha256"]):
                            raise ValueError(f"Andhra split provenance mismatch: {path}")
                        seen_assigned.add(path)
                    if path.casefold() in seen:
                        raise ValueError(f"Duplicate tracker source: {path}")
                    seen.add(path.casefold())
                    key = "tracker:" + hashlib.sha256(
                        (path.casefold() + "\0" + source["sha256"]).encode("utf-8")
                    ).hexdigest()
                    category = "andhra_pradesh" if is_batch else db_path.parent.name
                    self.documents[key] = {
                        "id": key, "kind": "Collection tracker", "title": path.replace("\\", "/").rsplit("/", 1)[-1],
                        "collection": category, "source_path": path, "sha256": source["sha256"],
                        "expected_pages": source["page_count"], "source_status": source["status"],
                        "source_error": source["error"], "parts": [(1, source["page_count"], db_path)],
                    }
        if seen_assigned != set(assigned):
            raise ValueError("Andhra batch databases do not match the split ledger")

    def source_file(self, document):
        return resolve_source(document["source_path"], self.mappings)

    def details(self, document):
        pages = {}
        for first, last, path in document["parts"]:
            with closing(readonly(path)) as db:
                if document["kind"] == "Ebooks":
                    rows = db.execute(
                        "SELECT page_number,status,error FROM pages WHERE book_id=? AND page_number BETWEEN ? AND ?",
                        (document["book_id"], first, last),
                    )
                else:
                    rows = db.execute(
                        "SELECT page_number,status,error FROM pages WHERE source_path=?",
                        (document["source_path"],),
                    )
                for row in rows:
                    number = row["page_number"]
                    if number in pages:
                        raise ValueError(f"Duplicate page {number} in {document['id']}")
                    pages[number] = dict(row)
        expected = document["expected_pages"]
        return {
            "pages": [pages[n] for n in sorted(pages)],
            "available_pages": len(pages),
            "expected_pages": expected,
            "failed_pages": sum(row["status"] == "error" for row in pages.values()),
            "source_status": document.get("source_status"),
            "source_error": document.get("source_error"),
            "source_file": str(self.source_file(document)),
            "source_exists": self.source_file(document).is_file(),
            "sha256": document["sha256"],
        }

    def page(self, document, number):
        for first, last, path in document["parts"]:
            if last is None or not first <= number <= last:
                continue
            with closing(readonly(path)) as db:
                if document["kind"] == "Ebooks":
                    row = db.execute(
                        "SELECT status,text,error FROM pages WHERE book_id=? AND page_number=?",
                        (document["book_id"], number),
                    ).fetchone()
                    if row:
                        return {"status": row["status"], "text": row["text"], "error": row["error"]}
                else:
                    row = db.execute(
                        "SELECT status,native_text,ocr_text,error FROM pages WHERE source_path=? AND page_number=?",
                        (document["source_path"], number),
                    ).fetchone()
                    if row:
                        return dict(row)
        return {"status": "missing", "error": "No recorded result for this page."}


class ReviewStore:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with closing(sqlite3.connect(path)) as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS reviews (
                    document_id TEXT PRIMARY KEY, decision TEXT NOT NULL, note TEXT NOT NULL,
                    updated_at TEXT NOT NULL, source_path TEXT NOT NULL, source_sha256 TEXT NOT NULL,
                    snapshot_json TEXT NOT NULL
                )"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS review_history (
                    event_id INTEGER PRIMARY KEY, document_id TEXT NOT NULL, decision TEXT NOT NULL,
                    note TEXT NOT NULL, updated_at TEXT NOT NULL, source_path TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL, snapshot_json TEXT NOT NULL
                )"""
            )
            db.commit()

    def all(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            return {row["document_id"]: dict(row) for row in db.execute("SELECT * FROM reviews")}

    def save(self, document, decision, note, snapshot):
        if decision not in DECISIONS or not isinstance(note, str) or len(note) > 10000:
            raise ValueError("Invalid decision or note (maximum 10,000 characters)")
        now = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            values = (document["id"], decision, note, now, document["source_path"],
                      document["sha256"], json.dumps(snapshot, ensure_ascii=False))
            db.execute(
                """INSERT INTO reviews VALUES (?,?,?,?,?,?,?)
                   ON CONFLICT(document_id) DO UPDATE SET
                   decision=excluded.decision,note=excluded.note,updated_at=excluded.updated_at,
                   source_path=excluded.source_path,source_sha256=excluded.source_sha256,
                   snapshot_json=excluded.snapshot_json""",
                values,
            )
            db.execute(
                """INSERT INTO review_history
                   (document_id,decision,note,updated_at,source_path,source_sha256,snapshot_json)
                   VALUES (?,?,?,?,?,?,?)""",
                values,
            )
            db.commit()
        return now


class ReviewServer(ThreadingHTTPServer):
    def __init__(self, address, catalog, store):
        super().__init__(address, ReviewHandler)
        self.catalog = catalog
        self.store = store
        self.token = secrets.token_urlsafe(32)


class ReviewHandler(BaseHTTPRequestHandler):
    def check_host(self):
        return self.headers.get("Host") == f"{ADDRESS}:{self.server.server_port}"

    def send_data(self, status, data, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; frame-src 'self'")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, data, status=200):
        self.send_data(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def document(self, params):
        key = params.get("id", [""])[0]
        if key not in self.server.catalog.documents:
            raise ValueError("Unknown document")
        return self.server.catalog.documents[key]

    def do_GET(self):
        if not self.check_host():
            self.send_error(403)
            return
        url = urlsplit(self.path)
        params = parse_qs(url.query)
        try:
            if url.path == "/":
                self.send_data(200, HTML.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/documents":
                reviews = self.server.store.all()
                items = []
                for doc in self.server.catalog.documents.values():
                    item = {key: doc[key] for key in ("id", "kind", "title", "collection", "expected_pages")}
                    item["review"] = reviews.get(doc["id"])
                    items.append(item)
                self.send_json({"documents": items, "token": self.server.token})
            elif url.path == "/api/document":
                doc = self.document(params)
                self.send_json(self.server.catalog.details(doc))
            elif url.path == "/api/page":
                doc = self.document(params)
                number = int(params.get("number", ["0"])[0])
                if number < 1:
                    raise ValueError("Invalid page number")
                self.send_json(self.server.catalog.page(doc, number))
            elif url.path == "/api/page-image":
                doc = self.document(params)
                number = int(params.get("number", ["0"])[0])
                self.send_data(200, render_page(self.server.catalog.source_file(doc), number), "image/png")
            elif url.path == "/pdf":
                self.send_pdf(self.server.catalog.source_file(self.document(params)))
            else:
                self.send_error(404)
        except (ValueError, KeyError) as exc:
            self.send_json({"error": str(exc)}, 400)
        except (OSError, sqlite3.Error, pymupdf.FileDataError) as exc:
            self.send_json({"error": str(exc)}, 500)

    def send_pdf(self, path):
        if not path.is_file() or path.suffix.casefold() != ".pdf":
            self.send_error(404, "Source PDF not found")
            return
        size = path.stat().st_size
        start, end = 0, size - 1
        requested = self.headers.get("Range")
        if requested:
            if not requested.startswith("bytes=") or "," in requested:
                self.send_error(416)
                return
            first, last = requested[6:].split("-", 1)
            if not first:
                length = int(last)
                start = max(0, size - length)
            else:
                start = int(first)
                if last:
                    end = min(int(last), end)
            if start > end or start < 0:
                self.send_error(416)
                return
        self.send_response(206 if requested else 200)
        self.send_header("Content-Type", mimetypes.guess_type(str(path))[0] or "application/pdf")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if requested:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with path.open("rb") as source:
            source.seek(start)
            remaining = end - start + 1
            while remaining:
                chunk = source.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def do_POST(self):
        if (not self.check_host() or self.headers.get("Origin") != f"http://{ADDRESS}:{self.server.server_port}"
                or self.headers.get("X-Review-Token") != self.server.token):
            self.send_error(403)
            return
        if self.path != "/api/review":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 40000:
                raise ValueError("Invalid request size")
            request = json.loads(self.rfile.read(length))
            doc = self.document({"id": [request["id"]]})
            details = self.server.catalog.details(doc)
            snapshot = {key: details[key] for key in ("available_pages", "expected_pages", "failed_pages", "source_status", "source_error")}
            updated = self.server.store.save(doc, request["decision"], request.get("note", ""), snapshot)
            self.send_json({"updated_at": updated, "snapshot": snapshot})
        except (ValueError, KeyError, TypeError) as exc:
            self.send_json({"error": str(exc)}, 400)
        except (OSError, sqlite3.Error) as exc:
            self.send_json({"error": str(exc)}, 500)


def main():
    if not HTML.is_file():
        raise FileNotFoundError(f"Review page not found: {HTML}")
    catalog = Catalog(WORKSPACE)
    store = ReviewStore(WORKSPACE / "07_evaluation" / "ocr-review" / "reviews.sqlite")
    server = ReviewServer((ADDRESS, PORT), catalog, store)
    url = f"http://{ADDRESS}:{PORT}/"
    print(f"Reviewing {len(catalog.documents)} documents at {url}")
    print(f"Decisions are saved separately in {store.path}")
    print("Press Ctrl+C to stop.")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping the viewer.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
