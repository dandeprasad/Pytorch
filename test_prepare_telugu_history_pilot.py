import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from prepare_sangraha_documents import sha256_file
from prepare_telugu_history_pilot import prepare


class PrepareTeluguHistoryPilotTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "passages.parquet"
        self.output = self.root / "pilot"
        self.checksums = self.root / "checksums.sha256"

    def write_source(self, rows):
        schema = pa.schema([
            ("passage_id", pa.string()), ("source_key", pa.string()),
            ("pdf_page_first", pa.int32()), ("pdf_page_last", pa.int32()),
            ("words", pa.int32()), ("script", pa.string()), ("text", pa.string()),
        ])
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), self.source)
        self.checksums.write_text(
            f"{sha256_file(self.source)}  {self.source}\n", encoding="utf-8"
        )

    def test_retains_every_record_and_provenance_and_reports_issues(self):
        rows = [
            {"passage_id": "1", "source_key": "book", "pdf_page_first": 2,
             "pdf_page_last": 3, "words": 3, "script": "telugu", "text": "  తెలుగు <unk>  "},
            {"passage_id": "2", "source_key": "book", "pdf_page_first": 4,
             "pdf_page_last": 4, "words": 3, "script": "telugu", "text": "తెలుగు <unk>"},
            {"passage_id": "3", "source_key": "book", "pdf_page_first": 5,
             "pdf_page_last": 5, "words": 0, "script": "latin", "text": None},
        ]
        self.write_source(rows)
        prepare(self.source, self.output, self.checksums)
        actual = pq.read_table(self.output / self.source.name).to_pylist()
        self.assertEqual(len(actual), 3)
        self.assertEqual(actual[0]["text"], "తెలుగు <unk>")
        self.assertEqual(actual[1]["text"], "తెలుగు <unk>")
        self.assertIsNone(actual[2]["text"])
        self.assertEqual([row["source_row"] for row in actual], [0, 1, 2])
        self.assertEqual(actual[0]["source_file"], self.source.name)
        self.assertEqual((actual[0]["passage_id"], actual[0]["source_key"],
                          actual[0]["pdf_page_first"], actual[0]["pdf_page_last"]),
                         ("1", "book", 2, 3))
        manifest = json.loads((self.output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["counts"]["duplicate_text_rows"], 1)
        self.assertEqual(manifest["counts"]["rows_with_unknown_marker"], 2)
        self.assertEqual(manifest["counts"]["empty_or_null_text"], 1)
        self.assertEqual(manifest["source_script_counts"], {"latin": 1, "telugu": 2})
        self.assertFalse(manifest["training_ready"])
        self.assertEqual(manifest["output_sha256"], sha256_file(self.output / self.source.name))

    def test_bad_checksum_does_not_publish(self):
        self.write_source([{"passage_id": "1", "text": "sample"}])
        self.checksums.write_text(f"{'0' * 64}  {self.source}\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            prepare(self.source, self.output, self.checksums)
        self.assertFalse(self.output.exists())

    def test_existing_output_is_not_overwritten(self):
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("unchanged", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            prepare(self.source, self.output, self.checksums)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "unchanged")


if __name__ == "__main__":
    unittest.main()
