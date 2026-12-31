import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from compare_history_translation_sample import load_samples, review_html
from prepare_sangraha_documents import sha256_file
from translate_history_sample import select_segments


class CompareHistoryTranslationSampleTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        source = root / "mixed.parquet"
        self.sample = root / "sample"
        self.sample.mkdir()
        pq.write_table(pa.Table.from_pylist([
            {"passage_id": "id", "script": "mixed", "source_key": "book",
             "pdf_page_first": 1, "pdf_page_last": 2,
             "text": "తెలుగు The following sentence has enough English letters to be chosen for a review."}
        ]), source)
        row = select_segments(source, ["id"])[0]
        row["translation"] = "మునుపటి అనువాదం"
        self.rows = [row]
        (self.sample / "manifest.json").write_text(json.dumps({
            "source_file": str(source), "source_sha256": sha256_file(source),
            "translation_count": 1,
        }), encoding="utf-8")
        (self.sample / "samples.json").write_text(json.dumps(self.rows), encoding="utf-8")

    def test_checks_previous_sample_against_original(self):
        rows, _ = load_samples(self.sample)
        self.assertEqual(rows, self.rows)
        self.rows[0]["text"] = "changed"
        (self.sample / "samples.json").write_text(json.dumps(self.rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "differs from its original"):
            load_samples(self.sample)

    def test_comparison_escapes_generated_text(self):
        self.rows[0]["madlad_translation"] = "<script>"
        report = review_html(self.rows)
        self.assertIn("&lt;script&gt;", report)
        self.assertNotIn("<script>", report)


if __name__ == "__main__":
    unittest.main()
