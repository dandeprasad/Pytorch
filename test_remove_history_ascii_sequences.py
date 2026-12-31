import json
import re
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from prepare_sangraha_documents import sha256_file
from remove_history_ascii_sequences import prepare
from screen_history_telugu_ratio import prepare as screen


class RemoveHistoryAsciiSequencesTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source.parquet"
        self.screened = self.root / "screened"
        self.output = self.root / "cleaned"
        self.rows = [
            {"passage_id": "one", "source_key": "book", "pdf_page_first": 2,
             "pdf_page_last": 2, "words": 23, "script": "mixed",
             "text": "క" * 60 + " A-9" * 21 + " देवनागरी &!"},
            {"passage_id": "two", "source_key": "book", "pdf_page_first": 3,
             "pdf_page_last": 4, "words": 21, "script": "mixed",
             "text": "క" * 60 + " b_123" * 20},
        ]
        pq.write_table(pa.Table.from_pylist(self.rows), self.source)
        screen([self.source], self.screened)

    def test_removes_only_ascii_letters_above_threshold_and_updates_counts(self):
        input_file = self.screened / "source-accepted.parquet"
        before = sha256_file(input_file)
        prepare(self.screened, self.output, 1)
        original = pq.read_table(input_file).to_pylist()
        actual = pq.read_table(self.output / "source-accepted-ascii-cleaned.parquet").to_pylist()
        self.assertEqual(actual[0]["text"], re.sub(r"[A-Za-z]+", "", self.rows[0]["text"]))
        self.assertEqual(actual[1]["text"], self.rows[1]["text"])
        self.assertEqual(actual[0]["ascii_sequences_removed"], 21)
        self.assertEqual(actual[1]["ascii_sequences_removed"], 0)
        self.assertEqual(actual[0]["original_all_letters_marks"], original[0]["all_letters_marks"])
        self.assertEqual(actual[0]["all_letters_marks"], original[0]["all_letters_marks"] - 21)
        for before_row, after_row in zip(original, actual):
            for key in before_row.keys() - {"text", "all_letters_marks"}:
                self.assertEqual(after_row[key], before_row[key])
        report = json.loads((self.output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(report["counts"]["modified_rows"], 1)
        self.assertEqual(report["counts"]["unchanged_rows"], 1)
        self.assertFalse(report["training_ready"])
        self.assertEqual(sha256_file(input_file), before)

    def test_refuses_unexpected_count_and_existing_output(self):
        with self.assertRaisesRegex(ValueError, "Expected 2"):
            prepare(self.screened, self.output, 2)
        self.assertFalse(self.output.exists())
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            prepare(self.screened, self.output, 1)


if __name__ == "__main__":
    unittest.main()
