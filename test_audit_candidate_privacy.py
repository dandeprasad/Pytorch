import io
import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from audit_candidate_privacy import scan_chunk
from prepare_indiccorpv2_candidate import sha256_file


class CandidatePrivacyTests(unittest.TestCase):
    def test_scans_pair_fields_without_copying_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pairs.jsonl"
            rows = [{"source": "normal", "target": "normal"},
                    {"source": "person@example.org", "target": "9876543210"}]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            chunk = {"path": path, "sha256": sha256_file(path), "records": 2,
                     "format": "jsonl", "fields": ["source", "target"]}
            findings = io.StringIO()
            counts = scan_chunk(chunk, findings)
            self.assertEqual(counts["records_with_indicators"], 1)
            self.assertEqual(json.loads(findings.getvalue())["record_number"], 2)
            self.assertNotIn("person@example.org", findings.getvalue())
            self.assertNotIn("9876543210", findings.getvalue())
            chunk["records"] = 3
            with self.assertRaises(ValueError):
                scan_chunk(chunk, io.StringIO())

    def test_text_rows_are_scanned(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "text.txt"
            path.write_text("hello\nsample@example.org\n", encoding="utf-8")
            chunk = {"path": path, "sha256": sha256_file(path), "records": 2,
                     "format": "text", "fields": ["text"]}
            self.assertEqual(scan_chunk(chunk, io.StringIO())["possible_email"], 1)

    def test_parquet_rows_keep_one_based_positions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.parquet"
            pq.write_table(pa.table({"text": ["normal", "sample@example.org"]}), path)
            chunk = {"path": path, "sha256": sha256_file(path), "records": 2,
                     "format": "parquet", "fields": ["text"]}
            findings = io.StringIO()
            counts = scan_chunk(chunk, findings)
            self.assertEqual(counts["possible_email"], 1)
            self.assertEqual(json.loads(findings.getvalue())["record_number"], 2)


if __name__ == "__main__":
    unittest.main()
