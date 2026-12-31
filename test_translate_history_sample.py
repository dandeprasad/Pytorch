import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from translate_history_sample import review_html, select_segments


class TranslationSampleTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.input = Path(self.tmp.name) / "mixed.parquet"
        self.text = "తెలుగు The following sentence has enough English letters to be chosen for a review."
        pq.write_table(pa.Table.from_pylist([
            {"passage_id": "id", "script": "mixed", "text": self.text,
             "source_key": "book", "pdf_page_first": 1, "pdf_page_last": 2},
        ]), self.input)

    def test_selects_exact_segment_without_changing_original(self):
        row = select_segments(self.input, ["id"])[0]
        self.assertEqual(row["text"], self.text)
        self.assertEqual(
            self.text[row["segment_start"]:row["segment_end"]], row["english_segment"]
        )
        self.assertTrue(row["english_segment"].startswith("The following"))

    def test_rejects_missing_or_duplicate_ids(self):
        with self.assertRaisesRegex(ValueError, "not found"):
            select_segments(self.input, ["missing"])
        with self.assertRaisesRegex(ValueError, "distinct"):
            select_segments(self.input, ["id", "id"])

    def test_review_escapes_text(self):
        row = select_segments(self.input, ["id"])[0]
        row["translation"] = "<script>"
        self.assertIn("&lt;script&gt;", review_html([row]))
        self.assertNotIn("<script>", review_html([row]))


if __name__ == "__main__":
    unittest.main()
