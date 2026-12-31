import http.client
import json
import sqlite3
import tempfile
import threading
import unittest
from contextlib import closing
from pathlib import Path

from ocr_review_server import Catalog, ReviewServer, ReviewStore, pymupdf


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def ebook_db(path, pages):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE books (id INTEGER, collection TEXT, identifier TEXT, source_path TEXT,
                source_sha256 TEXT, page_count INTEGER, source_metadata_json TEXT);
            CREATE TABLE pages (book_id INTEGER, page_number INTEGER, status TEXT, text TEXT, error TEXT);
        """)
        db.execute("INSERT INTO books VALUES (?,?,?,?,?,?,?)", (
            1, "Books", "one", r"C:\old\book.pdf", "ebookhash", 2, '{"title":"Test book"}'
        ))
        db.executemany("INSERT INTO pages VALUES (1,?,?,?,?)", pages)
        db.commit()


def tracker_db(path, sources, pages):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE sources (path TEXT, sha256 TEXT, page_count INTEGER, status TEXT, error TEXT);
            CREATE TABLE pages (source_path TEXT, page_number INTEGER, status TEXT,
                native_text TEXT, ocr_text TEXT, error TEXT);
        """)
        db.executemany("INSERT INTO sources VALUES (?,?,?,?,?)", sources)
        db.executemany("INSERT INTO pages VALUES (?,?,?,?,?,?)", pages)
        db.commit()


class OCRReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.raw = self.root / "raw"
        self.raw.mkdir()
        with pymupdf.open() as pdf:
            pdf.new_page(width=100, height=150)
            pdf.new_page(width=100, height=150)
            pdf.save(self.raw / "book.pdf")
        manifests = self.root / "manifests"
        write_json(manifests / "source-relocations-2026-12-30.json", {
            "path_prefix_mappings": [{"old_path": r"C:\old", "current_path": str(self.raw)}]
        })
        base = self.root / "02_extracted"
        ebook = base / "ebooks"
        ebook_db(ebook / "telugu-ocr-bulk" / "ocr.sqlite", [
            (1, "text", "first", None), (2, "text", "stale", None)
        ])
        ebook_db(ebook / "telugu-ocr-parallel" / "batch-01" / "ocr.sqlite", [
            (2, "text", "second", None)
        ])
        write_json(ebook / "telugu-ocr-parallel" / "ledger.json", {
            "prefix": [{"id": 1, "first": 1, "last": 1}],
            "batches": [[{"id": 1, "first": 2, "last": 2}]],
        })
        tracker = base / "collection-tracker-parallel-ocr" / "andhra_pradesh" / "ocr.sqlite"
        batch = base / "andhra-parallel-ocr" / "andhra-batch-01.sqlite"
        assigned = r"C:\old\assigned.pdf"
        deferred = r"C:\old\deferred.pdf"
        tracker_db(tracker, [
            (assigned, "assignedhash", None, "pending", None),
            (deferred, "deferredhash", 2, "running", None),
        ], [(deferred, 1, "ocr", "native", "deferred text", None)])
        tracker_db(batch, [(assigned, "assignedhash", 1, "complete", None)], [
            (assigned, 1, "ocr", "native", "batch text", None)
        ])
        write_json(base / "andhra-parallel-ocr" / "ledger.json", {
            "batches": [{"id": 1, "sources": [{"path": assigned, "sha256": "assignedhash"}]}]
        })
        write_json(manifests / "collection-tracker-relocation-2026-12-30.json", {
            "old_path": r"C:\tracker", "current_path": str(self.raw),
            "ocr_databases_and_ledger_sha256": {str(tracker): "digest"},
        })
        self.catalog = Catalog(self.root)
        self.store = ReviewStore(self.root / "review" / "reviews.sqlite")

    def test_split_results_and_deferred_tracker_are_not_duplicated(self):
        self.assertEqual(len(self.catalog.documents), 3)
        book = next(d for d in self.catalog.documents.values() if d["kind"] == "Ebooks")
        self.assertEqual(self.catalog.page(book, 1)["text"], "first")
        self.assertEqual(self.catalog.page(book, 2)["text"], "second")
        self.assertEqual(self.catalog.details(book)["available_pages"], 2)
        self.assertTrue(self.catalog.details(book)["source_exists"])
        assigned = next(d for d in self.catalog.documents.values() if d["title"] == "assigned.pdf")
        self.assertEqual(self.catalog.page(assigned, 1)["ocr_text"], "batch text")
        deferred = next(d for d in self.catalog.documents.values() if d["title"] == "deferred.pdf")
        self.assertEqual(self.catalog.details(deferred)["available_pages"], 1)
        self.assertEqual(self.catalog.page(deferred, 2)["status"], "missing")

    def test_invalid_split_fails_instead_of_silently_omitting_pages(self):
        ledger = self.root / "02_extracted" / "ebooks" / "telugu-ocr-parallel" / "ledger.json"
        write_json(ledger, {
            "prefix": [{"id": 1, "first": 1, "last": 1}],
            "batches": [[{"id": 1, "first": 1, "last": 2}]],
        })
        with self.assertRaisesRegex(ValueError, "gap or overlap"):
            Catalog(self.root)

    def test_review_persists_separately_and_keeps_history(self):
        doc = next(iter(self.catalog.documents.values()))
        snapshot = {"available_pages": 2, "failed_pages": 0}
        self.store.save(doc, "acceptable", "Checked", snapshot)
        self.store.save(doc, "needs_correction", "Page 2", snapshot)
        reopened = ReviewStore(self.store.path)
        self.assertEqual(reopened.all()[doc["id"]]["note"], "Page 2")
        with closing(sqlite3.connect(self.store.path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM review_history").fetchone()[0], 2)
        with self.assertRaises(ValueError):
            self.store.save(doc, "approved_for_training", "", snapshot)

    def test_http_pdf_ranges_and_authenticated_review(self):
        server = ReviewServer(("127.0.0.1", 0), self.catalog, self.store)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        host = f"127.0.0.1:{server.server_port}"
        client = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        self.addCleanup(client.close)
        client.request("GET", "/api/documents")
        response = client.getresponse()
        payload = json.loads(response.read())
        self.assertEqual(response.status, 200)
        doc = next(d for d in payload["documents"] if d["kind"] == "Ebooks")
        from urllib.parse import quote
        client.request("GET", f"/pdf?id={quote(doc['id'])}", headers={"Range": "bytes=0-3"})
        response = client.getresponse()
        self.assertEqual((response.status, response.read()), (206, b"%PDF"))
        client.request("GET", f"/api/page-image?id={quote(doc['id'])}&number=2")
        response = client.getresponse()
        self.assertEqual(response.status, 200)
        self.assertTrue(response.read().startswith(b"\x89PNG\r\n\x1a\n"))
        body = json.dumps({"id": doc["id"], "decision": "acceptable", "note": "Test"})
        client.request("POST", "/api/review", body, {"Content-Type": "application/json"})
        response = client.getresponse()
        response.read()
        self.assertEqual(response.status, 403)
        client.request("POST", "/api/review", body, {
            "Content-Type": "application/json", "Origin": f"http://{host}", "X-Review-Token": payload["token"]
        })
        response = client.getresponse()
        result = json.loads(response.read())
        self.assertEqual(response.status, 200)
        self.assertEqual(result["snapshot"]["available_pages"], 2)
        self.assertEqual(self.store.all()[doc["id"]]["decision"], "acceptable")


if __name__ == "__main__":
    unittest.main()
