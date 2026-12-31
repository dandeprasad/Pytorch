import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

import ocr_no_text_books as ocr


class OCRBookTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source.pdf"
        with pymupdf.open() as doc:
            for _ in range(3):
                doc.new_page(width=100, height=150)
            doc.save(self.source)
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.addCleanup(self.db.close)
        self.book = {
            "collection": "test collection",
            "identifier": "test-id",
            "source_path": str(self.source),
            "source_sha256": ocr.file_sha256(self.source),
            "page_count": 3,
            "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        }
        ocr.initialize(self.db, [self.book], {"configuration": "test"})

    def get_book(self):
        return self.db.execute("SELECT * FROM books").fetchone()

    def test_records_errors_and_resumes_without_reprocessing_pages(self):
        text = "తెలుగు\n"
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        with patch.object(ocr, "ROOT", self.root), patch.object(
            ocr, "run_ocr", side_effect=[(text, digest, ""), ValueError("bad page"), (text, digest, "")]
        ) as fake_ocr:
            ocr.process_book(self.db, self.get_book())
        self.assertEqual(fake_ocr.call_count, 3)
        pages = self.db.execute("SELECT page_number,status,text_sha256,error FROM pages ORDER BY page_number").fetchall()
        self.assertEqual([row["status"] for row in pages], ["text", "error", "text"])
        self.assertEqual(pages[0]["text_sha256"], digest)
        self.assertIn("bad page", pages[1]["error"])
        self.assertEqual(self.get_book()["status"], "complete_with_page_errors")

        self.db.execute("DELETE FROM pages WHERE page_number=3")
        self.db.execute("UPDATE books SET status='running'")
        self.db.commit()
        with patch.object(ocr, "ROOT", self.root), patch.object(
            ocr, "run_ocr", return_value=(text, digest, "")
        ) as resumed:
            ocr.process_book(self.db, self.get_book())
        self.assertEqual(resumed.call_count, 1)
        self.assertEqual(self.get_book()["status"], "complete_with_page_errors")
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM pages").fetchone()[0], 3)
        status = json.loads((self.root / "progress.json").read_text(encoding="utf-8"))
        self.assertEqual(status["page_status_counts"], {"error": 1, "text": 2})

    def test_source_checksum_mismatch_blocks_ocr(self):
        self.db.execute("UPDATE books SET source_sha256='wrong'")
        self.db.commit()
        with patch.object(ocr, "ROOT", self.root), patch.object(ocr, "run_ocr") as fake_ocr:
            ocr.process_book(self.db, self.get_book())
        fake_ocr.assert_not_called()
        self.assertEqual(self.get_book()["status"], "error")
        self.assertIn("SHA-256", self.get_book()["error"])
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM pages").fetchone()[0], 0)


if __name__ == "__main__":
    unittest.main()
