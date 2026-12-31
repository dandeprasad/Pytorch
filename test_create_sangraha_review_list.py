import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from create_sangraha_review_list import create_review_list
from prepare_sangraha_documents import sha256_file


class ReviewListTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pilot = self.root / "pilot"
        self.pilot.mkdir()
        self.output = self.root / "report.html"
        data = self.pilot / "input.parquet"
        pq.write_table(
            pa.Table.from_pylist([
                {"doc_id": "id1", "source_file": "raw.parquet", "source_row": 1,
                 "text": "A <script>alert('unsafe')</script> <unk>"},
                {"doc_id": "id2", "source_file": "raw.parquet", "source_row": 2,
                 "text": "A script alert unsafe unk"},
            ]),
            data,
        )
        conflicts = self.pilot / "id-conflicts.jsonl"
        conflicts.write_text(
            json.dumps({"source_file": "raw.parquet", "source_row": 1}) + "\n",
            encoding="utf-8",
        )
        manifest = {
            "counts": {"kept_rows": 2},
            "files": [{"output_file": data.name, "output_sha256": sha256_file(data)}],
            "conflict_report": {"file": conflicts.name, "sha256": sha256_file(conflicts)},
        }
        (self.pilot / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def test_includes_full_escaped_text_and_reasons(self):
        create_review_list(self.pilot, self.output)
        report = self.output.read_text(encoding="utf-8")
        self.assertIn("&lt;script&gt;alert(&#x27;unsafe&#x27;)&lt;/script&gt;", report)
        self.assertIn("&lt;unk&gt;", report)
        self.assertIn("Conflicting document ID", report)
        self.assertIn("raw.parquet", report)

    def test_refuses_to_overwrite_and_rejects_bad_checksum(self):
        self.output.write_text("unchanged", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            create_review_list(self.pilot, self.output)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "unchanged")
        self.output.unlink()
        (self.pilot / "id-conflicts.jsonl").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            create_review_list(self.pilot, self.output)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
