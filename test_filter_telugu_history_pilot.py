import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from filter_telugu_history_pilot import prepare
from prepare_sangraha_documents import sha256_file


class FilterHistoryPilotTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pilot = self.root / "pilot"
        self.pilot.mkdir()
        self.output = self.root / "separated"

    def write_pilot(self, rows):
        path = self.pilot / "input.parquet"
        pq.write_table(pa.Table.from_pylist(rows), path)
        (self.pilot / "manifest.json").write_text(
            json.dumps({"output_file": path.name, "output_sha256": sha256_file(path)}),
            encoding="utf-8",
        )

    def test_separates_labels_without_modifying_retained_rows(self):
        rows = [
            {"script": "latin", "text": "English", "source_row": 0},
            {"script": "mixed", "text": "తెలుగు and English", "source_row": 1},
            {"script": "telugu", "text": "తెలుగు", "source_row": 2},
        ]
        self.write_pilot(rows)
        prepare(self.pilot, self.output)
        self.assertEqual(pq.read_table(self.output / "telugu.parquet").to_pylist(), [rows[2]])
        self.assertEqual(
            pq.read_table(self.output / "mixed-pending-translation.parquet").to_pylist(),
            [rows[1]],
        )
        manifest = json.loads((self.output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["counts"], {
            "input_rows": 3, "telugu_rows": 1,
            "mixed_pending_translation_rows": 1, "latin_excluded_rows": 1,
        })
        self.assertFalse(manifest["training_ready"])
        self.assertEqual(pq.read_table(self.pilot / "input.parquet").to_pylist(), rows)

    def test_unexpected_label_does_not_publish(self):
        self.write_pilot([{"script": "unknown", "text": "text", "source_row": 0}])
        with self.assertRaisesRegex(ValueError, "Unexpected script labels"):
            prepare(self.pilot, self.output)
        self.assertFalse(self.output.exists())

    def test_rejects_modified_pilot(self):
        self.write_pilot([{"script": "telugu", "text": "text", "source_row": 0}])
        (self.pilot / "input.parquet").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            prepare(self.pilot, self.output)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
