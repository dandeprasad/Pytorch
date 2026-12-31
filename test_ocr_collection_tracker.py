import hashlib
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

import ocr_collection_tracker as ocr


class CollectionOCRTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.pdf = self.root / "sample.pdf"
        with pymupdf.open() as doc:
            page = doc.new_page()
            page.insert_text((72, 72), "Existing text")
            doc.new_page()
            doc.save(self.pdf)
        self.db = ocr.connect(self.root / "ocr.sqlite")
        self.addCleanup(self.db.close)
        ocr.prepare_database(self.db, "sample", {"language": "tel+eng"}, [self.pdf], {})

    def test_native_and_ocr_pages_checkpoint_and_resume(self):
        fake = ("తెలుగు and English", "imagehash", "")
        with patch.object(ocr, "ocr_page", return_value=fake) as run:
            source = self.db.execute("SELECT * FROM sources").fetchone()
            ocr.process_source(self.db, source, self.root)
        self.assertEqual(run.call_count, 1)
        rows = self.db.execute("SELECT * FROM pages ORDER BY page_number").fetchall()
        self.assertEqual([row["status"] for row in rows], ["native_text", "ocr"])
        self.assertIn("Existing text", rows[0]["native_text"])
        self.assertEqual(rows[1]["ocr_text"], fake[0])
        self.assertEqual(rows[1]["ocr_sha256"], hashlib.sha256(fake[0].encode("utf-8")).hexdigest())
        self.db.execute("DELETE FROM pages WHERE page_number=2")
        self.db.execute("UPDATE sources SET status='running'")
        self.db.commit()
        with patch.object(ocr, "ocr_page", return_value=fake) as resumed:
            ocr.process_source(self.db, self.db.execute("SELECT * FROM sources").fetchone(), self.root)
        self.assertEqual(resumed.call_count, 1)
        self.assertEqual(self.db.execute("SELECT status FROM sources").fetchone()[0], "complete")
        self.assertEqual(self.db.execute("SELECT count(*) FROM pages").fetchone()[0], 2)

    def test_changed_source_is_not_processed(self):
        self.db.execute("UPDATE sources SET sha256='wrong'")
        self.db.commit()
        with patch.object(ocr, "ocr_page") as run:
            ocr.process_source(self.db, self.db.execute("SELECT * FROM sources").fetchone(), self.root)
        run.assert_not_called()
        row = self.db.execute("SELECT status,error FROM sources").fetchone()
        self.assertEqual(row["status"], "error")
        self.assertIn("checksum", row["error"])

    def test_page_failure_is_saved_without_losing_native_text(self):
        with patch.object(ocr, "ocr_page", side_effect=ValueError("test failure")):
            ocr.process_source(self.db, self.db.execute("SELECT * FROM sources").fetchone(), self.root)
        self.assertEqual(self.db.execute("SELECT status FROM sources").fetchone()[0], "complete_with_page_errors")
        self.assertIn("test failure", self.db.execute("SELECT error FROM pages WHERE page_number=2").fetchone()[0])


if __name__ == "__main__":
    unittest.main()
