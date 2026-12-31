import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from audit_ocr_split_text import page_flags, scan


class OCRTextScreenTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.db_path = self.root / "ocr.sqlite"
        with closing(sqlite3.connect(self.db_path)) as db:
            with db:
                db.execute("CREATE TABLE pages (book_id INTEGER, page_number INTEGER, status TEXT, text TEXT, error TEXT)")
                db.executemany("INSERT INTO pages VALUES (?, ?, ?, ?, ?)", [
                    (1, 1, "text", "తెలుగు పరీక్ష", None),
                    (1, 2, "text", "తెలుగు test@example.org", None),
                    (2, 1, "text", "   ", None),
                    (3, 1, "text", "తెలుగు పుస్తకం", None),
                ])

    def reference(self, book, page, digest):
        return {"kind": "Ebooks", "recorded_status": "text", "book_id": book,
                "page_number": page, "source_database": str(self.db_path), "source_sha256": digest}

    def test_flagged_page_holds_all_pages_with_same_checksum(self):
        rows = [self.reference(1, 1, "a"), self.reference(1, 2, "a"),
                self.reference(2, 1, "b"), self.reference(3, 1, "c")]
        (self.root / "working-pages.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        result, counts = scan(self.root, bytearray([0, 0, 1, 2]), self.root / "findings.jsonl")
        self.assertEqual(list(result), [3, 3, 3, 2])
        self.assertEqual(counts["pages_with_findings"], 2)
        self.assertEqual(counts["pages_held_by_screen"], 3)
        self.assertEqual(counts["possible_email"], 1)
        self.assertEqual(counts["empty_selected_text"], 1)

    def test_missing_or_changed_page_is_rejected(self):
        with closing(sqlite3.connect(self.db_path)) as db:
            with self.assertRaisesRegex(ValueError, "Missing, duplicate or changed"):
                page_flags(self.reference(1, 3, "a"), db)
            reference = self.reference(1, 1, "a")
            reference["recorded_status"] = "ocr"
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                page_flags(reference, db)

    def test_tracker_uses_text_for_recorded_status(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE pages (source_path TEXT, page_number INTEGER, status TEXT, "
                       "native_text TEXT, ocr_text TEXT, error TEXT)")
            db.execute("INSERT INTO pages VALUES (?, ?, ?, ?, ?, ?)",
                       ("book.pdf", 1, "ocr", "test@example.org", "తెలుగు పుస్తకం", None))
            reference = {"kind": "Collection tracker", "recorded_status": "ocr",
                         "historical_source_path": "book.pdf", "page_number": 1}
            self.assertEqual(page_flags(reference, db), [])


if __name__ == "__main__":
    unittest.main()
