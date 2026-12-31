import io
import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from audit_dakshina_cross_source_overlap import scan_chunk
from prepare_indiccorpv2_candidate import sha256_file


class CrossSourceOverlapTests(unittest.TestCase):
    def test_samanantar_compares_target_only_and_preserves_references(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            rows = [{"source": "hello", "target": "other"},
                    {"source": "other", "target": "  HELLO  "}]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            chunk = {"path": path, "sha256": sha256_file(path), "records": 2, "format": "jsonl"}
            native = {"hello": [{"set": "wiki_valid", "line": 5},
                                {"set": "wiki_valid", "line": 9}]}
            found = io.StringIO()
            counts = scan_chunk(chunk, "samanantar", native, found)
            record = json.loads(found.getvalue())
            self.assertEqual(counts["matching_records"], 1)
            self.assertEqual(counts["matched_wiki_valid"], 1)
            self.assertEqual(record["record_number"], 2)
            self.assertEqual(len(record["heldout_matches"]), 2)
            self.assertNotIn("HELLO", found.getvalue())

    def test_text_source_count_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.txt"
            path.write_text("hi\n", encoding="utf-8")
            chunk = {"path": path, "sha256": sha256_file(path), "records": 2, "format": "text"}
            with self.assertRaises(ValueError):
                scan_chunk(chunk, "indiccorpv2", {}, io.StringIO())

    def test_parquet_rows_use_one_based_positions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.parquet"
            pq.write_table(pa.table({"text": ["normal", " HELLO "]}), path)
            chunk = {"path": path, "sha256": sha256_file(path), "records": 2, "format": "parquet"}
            native = {"hello": [{"set": "wiki_valid", "line": 5}]}
            found = io.StringIO()
            counts = scan_chunk(chunk, "sangraha", native, found)
            self.assertEqual(counts["matching_records"], 1)
            self.assertEqual(json.loads(found.getvalue())["record_number"], 2)
            chunk["records"] = 1
            with self.assertRaises(ValueError):
                scan_chunk(chunk, "sangraha", native, io.StringIO())
            chunk["records"] = 2
            chunk["sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                scan_chunk(chunk, "sangraha", native, io.StringIO())


if __name__ == "__main__":
    unittest.main()
