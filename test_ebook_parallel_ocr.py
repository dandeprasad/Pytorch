import hashlib
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

import ocr_no_text_books as job
import run_ebook_parallel_ocr as parallel


class ParallelEbookTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source.pdf"
        with pymupdf.open() as doc:
            for _ in range(10):
                doc.new_page(width=100, height=150)
            doc.save(self.source)
        self.book = {
            "collection": "test collection",
            "identifier": "test-id",
            "source_path": str(self.source),
            "source_sha256": job.file_sha256(self.source),
            "page_count": 10,
            "license_url": "test-license",
        }
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.addCleanup(self.db.close)
        job.initialize(self.db, [self.book], {"configuration": "test"})

    def test_split_covers_each_page_exactly_once(self):
        books = [{"id": i + 1, "page_count": count} for i, count in enumerate([20, 100, 25])]
        cutoff, prefix, batches = parallel.split_books(books)
        self.assertEqual(cutoff, 135)
        before = {(x["id"], page) for x in prefix for page in range(x["first"], x["last"] + 1)}
        after = [(x["id"], page) for batch in batches for x in batch
                 for page in range(x["first"], x["last"] + 1)]
        all_pages = {(b["id"], page) for b in books for page in range(1, b["page_count"] + 1)}
        self.assertEqual(len(before), 135)
        self.assertEqual(len(after), 10)
        self.assertEqual(len(set(after)), len(after))
        self.assertFalse(before.intersection(after))
        self.assertEqual(before.union(after), all_pages)

    def test_partial_range_checkpoints_and_resumes(self):
        text = "test text"
        digest = hashlib.sha256(text.encode()).hexdigest()
        book = self.db.execute("SELECT * FROM books").fetchone()
        with patch.object(job, "run_ocr", return_value=(text, digest, "")) as ocr:
            parallel.process_partial(self.db, book, 6, 8)
            self.db.execute("DELETE FROM pages WHERE page_number=8")
            self.db.execute("UPDATE books SET status='running'")
            self.db.commit()
            parallel.process_partial(self.db, book, 6, 8)
        self.assertEqual(ocr.call_count, 4)
        self.assertEqual([row[0] for row in self.db.execute(
            "SELECT page_number FROM pages ORDER BY page_number"
        )], [6, 7, 8])
        self.assertEqual(self.db.execute("SELECT status FROM books").fetchone()[0], "partial_parallel")

    def test_partial_range_rejects_wrong_checksum(self):
        self.db.execute("UPDATE books SET source_sha256='wrong'")
        self.db.commit()
        with patch.object(job, "run_ocr") as ocr:
            parallel.process_partial(self.db, self.db.execute("SELECT * FROM books").fetchone(), 6, 8)
        ocr.assert_not_called()
        status, error = self.db.execute("SELECT status,error FROM books").fetchone()
        self.assertEqual(status, "error")
        self.assertIn("SHA-256", error)

    def test_batch_preserves_original_id_and_detects_changed_provenance(self):
        self.db.execute("UPDATE books SET id=862")
        self.db.commit()
        books = {book["id"]: book for book in parallel.immutable_books(self.db)}
        items = [{"id": 862, "first": 6, "last": 10}]
        ledger = {"original_config": {"test": 1}, "original_books_sha256": "test"}
        batch = sqlite3.connect(":memory:")
        batch.row_factory = sqlite3.Row
        self.addCleanup(batch.close)
        parallel.prepare_batch(batch, items, books, ledger)
        parallel.prepare_batch(batch, items, books, ledger)
        self.assertEqual(batch.execute("SELECT id FROM books").fetchone()[0], 862)
        batch.execute("UPDATE books SET source_sha256='wrong'")
        batch.commit()
        with self.assertRaisesRegex(ValueError, "provenance"):
            parallel.prepare_batch(batch, items, books, ledger)

    def test_split_refuses_suffix_pages_already_in_original(self):
        self.db.execute("UPDATE books SET page_count=100")
        self.db.execute(
            "INSERT INTO pages (book_id,page_number,status,completed_at) VALUES (1,100,'empty',?)",
            (job.now(),),
        )
        self.db.commit()
        with self.assertRaisesRegex(ValueError, "already has processed pages"):
            parallel.create_ledger(self.db, {})


if __name__ == "__main__":
    unittest.main()
