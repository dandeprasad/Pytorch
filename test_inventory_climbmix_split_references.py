import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from inventory_climbmix_split_references import build, scan
from prepare_indiccorpv2_candidate import sha256_file


class ClimbMixReferencesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        for index in range(3):
            pq.write_table(pa.table({"text": [f"document {index}"]}),
                           self.source / f"shard_{index:05d}.parquet")

    def test_reference_inventory_reserves_last_shard(self):
        output = self.root / "output"
        report = build(self.source, output, train_shards=2)
        records = [json.loads(line) for line in (output / "shards.jsonl").read_text().splitlines()]
        self.assertEqual([row["split"] for row in records], ["train", "train", "validation"])
        self.assertEqual(report["counts"]["train"]["rows"], 2)
        self.assertEqual(report["counts"]["validation"]["rows"], 1)
        self.assertEqual(report["references"]["sha256"], sha256_file(output / "shards.jsonl"))
        self.assertFalse(report["training_ready"])

    def test_missing_or_unexpected_shard_fails(self):
        (self.source / "shard_00002.parquet").unlink()
        with self.assertRaisesRegex(ValueError, "Shard inventory mismatch"):
            scan(self.source, 2)
        pq.write_table(pa.table({"text": ["extra"]}), self.source / "shard_00003.parquet")
        with self.assertRaisesRegex(ValueError, "Shard inventory mismatch"):
            scan(self.source, 2)

    def test_non_text_schema_rejected(self):
        pq.write_table(pa.table({"other": ["x"]}), self.source / "shard_00000.parquet")
        with self.assertRaisesRegex(ValueError, "Unexpected Parquet schema"):
            scan(self.source, 2)


if __name__ == "__main__":
    unittest.main()
