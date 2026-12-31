import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from prepare_sangraha_documents import prepare, sha256_file


class PrepareDocumentsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.output = self.root / "candidate"
        self.checksums = self.root / "checksums.sha256"

    def write_source(self, records):
        path = self.source / "input.parquet"
        pq.write_table(pa.Table.from_pylist(records), path)
        self.checksums.write_text(f"{sha256_file(path)}  {path}\n", encoding="utf-8")
        return path

    def run_prepare(self):
        return prepare(self.source, self.output, self.checksums)

    def test_preserves_documents_provenance_and_deduplicates(self):
        text = "  తెలుగు వాక్యం మొదటి పంక్తి\nరెండవ పంక్తి ఉంది  "
        self.write_source(
            [
                {"doc_id": "one", "text": text},
                {"doc_id": "two", "text": text},
                {"doc_id": "three", "text": "short"},
                {"doc_id": "four", "text": ""},
            ]
        )
        self.run_prepare()
        rows = pq.read_table(self.output / "input.parquet").to_pylist()
        self.assertEqual(
            rows,
            [{"doc_id": "one", "text": text.strip(), "source_file": "input.parquet", "source_row": 0}],
        )
        manifest = json.loads((self.output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["counts"]["input_rows"], 4)
        self.assertEqual(manifest["counts"]["duplicate_rows"], 1)
        self.assertEqual(manifest["counts"]["short_rows"], 1)
        self.assertEqual(manifest["counts"]["empty_rows"], 1)
        self.assertFalse(manifest["training_ready"])
        self.assertEqual(manifest["files"][0]["output_sha256"], sha256_file(self.output / "input.parquet"))

    def test_rejects_missing_id(self):
        text = "A sufficiently long first document."
        self.write_source([{"doc_id": "", "text": text}])
        with self.assertRaises(ValueError):
            self.run_prepare()
        self.assertFalse(self.output.exists())

    def test_preserves_and_reports_all_records_for_conflicting_ids(self):
        text = "A sufficiently long first document."
        self.write_source(
            [
                {"doc_id": "other", "text": text},
                {"doc_id": "same", "text": text},
                {"doc_id": "same", "text": text + " Changed."},
            ]
        )
        self.run_prepare()
        rows = pq.read_table(self.output / "input.parquet").to_pylist()
        self.assertEqual([row["source_row"] for row in rows], [0, 1, 2])
        report = [
            json.loads(line)
            for line in (self.output / "id-conflicts.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual([row["source_row"] for row in report], [1, 2])
        self.assertNotEqual(report[0]["text_sha256"], report[1]["text_sha256"])
        manifest = json.loads((self.output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["conflicting_ids"], 1)
        self.assertEqual(manifest["counts"]["conflicting_id_rows_preserved"], 2)

    def test_rejects_bad_checksum_without_publishing(self):
        self.write_source([{"doc_id": "one", "text": "A sufficiently long first document."}])
        self.checksums.write_text(f"{'0' * 64}  input.parquet\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.run_prepare()
        self.assertFalse(self.output.exists())

    def test_does_not_overwrite_existing_output(self):
        self.write_source([{"doc_id": "one", "text": "A sufficiently long first document."}])
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("unchanged", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.run_prepare()
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "unchanged")


if __name__ == "__main__":
    unittest.main()
