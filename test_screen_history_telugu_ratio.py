import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from prepare_sangraha_documents import sha256_file
from screen_history_telugu_ratio import classify, prepare


class ScreenHistoryTeluguRatioTest(unittest.TestCase):
    def test_strict_boundary_counts_marks_not_digits_or_punctuation(self):
        self.assertEqual(classify("క క ABC 123!"), ("pending", 2, 5))
        self.assertEqual(classify("కి A!"), ("accepted", 2, 3))
        self.assertEqual(classify("English ౧౨"), ("skipped_no_telugu", 0, 7))
        self.assertEqual(classify(None), ("skipped_no_telugu", 0, 0))

    def test_partition_preserves_originals_and_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "input.parquet"
            out = root / "output"
            rows = [
                {"passage_id": "one", "source_key": "book", "pdf_page_first": 1,
                 "pdf_page_last": 1, "words": 3, "script": "latin", "text": "కి A!"},
                {"passage_id": "two", "source_key": "book", "pdf_page_first": 2,
                 "pdf_page_last": 2, "words": 3, "script": "mixed", "text": "క క ABC"},
                {"passage_id": "three", "source_key": "book", "pdf_page_first": 3,
                 "pdf_page_last": 3, "words": 1, "script": "latin", "text": "English"},
            ]
            pq.write_table(pa.Table.from_pylist(rows), source)
            digest = sha256_file(source)
            prepare([source], out)
            accepted = pq.read_table(out / "input-accepted.parquet").to_pylist()
            pending = pq.read_table(out / "input-pending.parquet").to_pylist()
            self.assertEqual({key: accepted[0][key] for key in rows[0]}, rows[0])
            self.assertEqual({key: pending[0][key] for key in rows[1]}, rows[1])
            self.assertEqual(accepted[0]["source_row"], 0)
            self.assertEqual(pending[0]["source_row"], 1)
            self.assertEqual(accepted[0]["telugu_letters_marks"], 2)
            self.assertEqual(accepted[0]["all_letters_marks"], 3)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["counts"], {
                "input_rows": 3, "accepted": 1, "pending": 1, "skipped_no_telugu": 1,
            })
            self.assertFalse(manifest["training_ready"])
            self.assertEqual(sha256_file(source), digest)
            with self.assertRaises(FileExistsError):
                prepare([source], out)


if __name__ == "__main__":
    unittest.main()
