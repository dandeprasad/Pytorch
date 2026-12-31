import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from create_history_quality_review import create_review_list
from prepare_sangraha_documents import sha256_file


class HistoryQualityReviewTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pilot = self.root / "pilot"
        self.pilot.mkdir()
        self.output = self.root / "review.html"
        self.data = self.pilot / "telugu.parquet"
        rows = [
            {"passage_id": "one", "source_key": "book1", "pdf_page_first": 1,
             "pdf_page_last": 1, "source_file": "raw.parquet", "source_row": 0,
             "script": "telugu", "text": "తెలుగు " + "word " * 21 + "<script>"},
            {"passage_id": "two", "source_key": "book2", "pdf_page_first": 2,
             "pdf_page_last": 2, "source_file": "raw.parquet", "source_row": 1,
             "script": "telugu", "text": "తెలుగు देवनागरी"},
            {"passage_id": "three", "source_key": "book3", "pdf_page_first": 3,
             "pdf_page_last": 3, "source_file": "raw.parquet", "source_row": 2,
             "script": "telugu", "text": "తెలుగు పదాలు"},
            {"passage_id": "four", "source_key": "book3", "pdf_page_first": 4,
             "pdf_page_last": 4, "source_file": "raw.parquet", "source_row": 3,
             "script": "telugu", "text": "తెలుగు పదాలు"},
        ]
        pq.write_table(pa.Table.from_pylist(rows), self.data)
        (self.pilot / "manifest.json").write_text(json.dumps({
            "outputs": {"telugu": {"file": self.data.name, "sha256": sha256_file(self.data)}},
            "counts": {"telugu_rows": len(rows)},
        }), encoding="utf-8")

    def test_includes_categories_duplicate_provenance_and_escaped_full_text(self):
        before = sha256_file(self.data)
        create_review_list(self.pilot, self.output)
        report = self.output.read_text(encoding="utf-8")
        self.assertIn("More than 20 ASCII words", report)
        self.assertIn("Devanagari characters, no ASCII words", report)
        self.assertIn("Exact duplicate group 1", report)
        self.assertIn("three — book3", report)
        self.assertIn("four — book3", report)
        self.assertIn("&lt;script&gt;", report)
        self.assertNotIn("<script>", report)
        self.assertEqual(before, sha256_file(self.data))

    def test_rejects_bad_checksum_and_existing_output(self):
        self.output.write_text("unchanged", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            create_review_list(self.pilot, self.output)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "unchanged")
        self.output.unlink()
        self.data.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            create_review_list(self.pilot, self.output)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
