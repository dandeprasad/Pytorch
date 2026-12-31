import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from prepare_indiccorpv2_candidate import sha256_file
from prepare_other_testing_sources import assignment_values, materialize, validate


class TestingSourcesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "output"
        jsonl = self.root / "pairs.jsonl"
        jsonl.write_text('{"source":"one","target":"first"}\n'
                         '{"source":"two","target":"second"}\n'
                         '{"source":"three","target":"third"}\n'
                         '{"source":"four","target":"fourth"}\n', encoding="utf-8")
        parquet = self.root / "structured.parquet"
        pq.write_table(pa.table({"doc_id": ["a", "b", "c"], "text": ["one", "two", "three"]}), parquet)
        self.entries = []
        for path, codes in ((jsonl, [0, 1, 2, 3]), (parquet, [3, 0, 0])):
            assignments = self.root / (path.name + ".assignments.parquet")
            pq.write_table(pa.table({"assignment": pa.array(codes, type=pa.uint8())}), assignments)
            self.entries.append({"source": str(path), "source_sha256": sha256_file(path), "rows": len(codes),
                                 "assignment": str(assignments), "assignment_sha256": sha256_file(assignments)})
        self.specs = ({}, {"testing": {"license": "test", "entries": self.entries, "expected_train": 3}})
        self.patcher = patch("prepare_other_testing_sources.load_specs", return_value=self.specs)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_selects_only_training_and_preserves_structured_rows(self):
        report = materialize(self.root, self.output)
        self.assertEqual(report["datasets"]["testing"]["train_rows"], 3)
        self.assertEqual((self.output / "testing" / "pairs.jsonl").read_text(encoding="utf-8"),
                         '{"source":"one","target":"first"}\n')
        self.assertEqual(pq.read_table(self.output / "testing" / "structured.parquet").to_pylist(),
                         [{"doc_id": "b", "text": "two"}, {"doc_id": "c", "text": "three"}])
        self.assertEqual(validate(self.root, self.output)["counts"], {"testing": 3})

    def test_tampering_is_rejected_even_with_updated_output_hash(self):
        report = materialize(self.root, self.output)
        path = self.output / "testing" / "pairs.jsonl"
        path.write_text('{"source":"two","target":"second"}\n', encoding="utf-8")
        report["datasets"]["testing"]["files"][0]["sha256"] = sha256_file(path)
        (self.output / "manifest.json").write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaises(ValueError):
            validate(self.root, self.output)
        self.assertFalse((self.output / "validation.json").exists())

    def test_unrecognized_assignment_is_rejected(self):
        item = self.entries[0]
        path = Path(item["assignment"])
        pq.write_table(pa.table({"assignment": pa.array([0, 1, 2, 9], type=pa.uint8())}), path)
        item["assignment_sha256"] = sha256_file(path)
        with self.assertRaises(ValueError):
            assignment_values(item)

    def test_tampered_parquet_rows_are_rejected(self):
        report = materialize(self.root, self.output)
        path = self.output / "testing" / "structured.parquet"
        pq.write_table(pa.table({"doc_id": ["a", "c"], "text": ["one", "three"]}), path)
        report["datasets"]["testing"]["files"][1]["sha256"] = sha256_file(path)
        (self.output / "manifest.json").write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaises(ValueError):
            validate(self.root, self.output)
        self.assertFalse((self.output / "validation.json").exists())


if __name__ == "__main__":
    unittest.main()
