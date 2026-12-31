import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from filter_history_ascii_review import prepare
from prepare_sangraha_documents import sha256_file


class FilterHistoryAsciiReviewTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pilot = self.root / "pilot"
        self.pilot.mkdir()
        self.output = self.root / "filtered"
        self.data = self.pilot / "telugu.parquet"
        self.rows = [
            {"script": "telugu", "text": "తెలుగు " + "word " * 20, "source_row": 0},
            {"script": "telugu", "text": "తెలుగు " + "word " * 21, "source_row": 1},
            {"script": "telugu", "text": "తెలుగు देवनागरी", "source_row": 2},
            {"script": "telugu", "text": "తెలుగు देवनागरी", "source_row": 3},
        ]
        pq.write_table(pa.Table.from_pylist(self.rows), self.data)
        (self.pilot / "manifest.json").write_text(json.dumps({
            "source_id": "test",
            "counts": {"telugu_rows": len(self.rows)},
            "outputs": {"telugu": {"file": self.data.name, "sha256": sha256_file(self.data)}},
        }), encoding="utf-8")

    def test_boundary_partition_preserves_fields_duplicates_and_input(self):
        original_hash = sha256_file(self.data)
        prepare(self.pilot, self.output)
        self.assertEqual(pq.read_table(self.output / "telugu-retained.parquet").to_pylist(),
                         [self.rows[0], self.rows[2], self.rows[3]])
        self.assertEqual(pq.read_table(self.output / "ascii-over-20-excluded.parquet").to_pylist(),
                         [self.rows[1]])
        manifest = json.loads((self.output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["counts"], {"input_rows": 4, "retained": 3, "excluded": 1})
        self.assertFalse(manifest["training_ready"])
        self.assertEqual(sha256_file(self.data), original_hash)
        for item in manifest["outputs"].values():
            self.assertEqual(sha256_file(self.output / item["file"]), item["sha256"])

    def test_refuses_overwrite_and_invalid_input(self):
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            prepare(self.pilot, self.output)
        self.output.rmdir()
        self.data.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            prepare(self.pilot, self.output)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
