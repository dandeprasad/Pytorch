import json
import tempfile
import unittest
from pathlib import Path

import pyarrow.parquet as pq

from audit_indiccorp_content_groups import audit, keys, validate
from prepare_indiccorpv2_candidate import sha256_file


def save(path, value):
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


class IndicCorpGroupingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.candidate = root / "candidate"
        self.candidate.mkdir()
        self.source = self.candidate / "manifest.json"
        self.output = root / "groups"
        shared = "a" * 80
        rows = [shared + "b" * 100, shared + "c" * 100, "d" * 80 + "c" * 100,
                "A short line", "a  SHORT line", "different line"]
        shard = self.candidate / "shard.txt"
        shard.write_text("\n".join(rows) + "\n", encoding="utf-8")
        counts = {"kept_rows": len(rows), "review_rows": 0}
        save(self.source, {"source_id": "ai4bharat-indiccorpv2", "training_ready": False,
                           "counts": counts, "shards": [{"output": shard.name,
                           "output_sha256": sha256_file(shard), "counts": {"kept_rows": len(rows)}}]})
        save(self.candidate / "validation.json", {"status": "passed", "training_ready": False,
                                                  "manifest_sha256": sha256_file(self.source), "counts": counts})

    def test_exact_and_fragment_groups_recompute(self):
        result = audit(self.source, self.output)
        self.assertEqual(result["counts"]["records"], 6)
        self.assertEqual(result["counts"]["short_records"], 3)
        self.assertEqual(result["counts"]["full_text_groups"], 1)
        self.assertEqual(result["counts"]["prefix_groups"], 1)
        self.assertEqual(result["counts"]["suffix_groups"], 1)
        members = pq.read_table(self.output / "members.parquet").to_pylist()
        self.assertEqual(members, [{"position": 0, "root": 0}, {"position": 1, "root": 0},
                                   {"position": 2, "root": 0}, {"position": 3, "root": 3},
                                   {"position": 4, "root": 3}])
        self.assertEqual(validate(self.source, self.output)["counts"], result["counts"])

    def test_candidate_change_is_rejected(self):
        audit(self.source, self.output)
        (self.candidate / "shard.txt").write_text("changed\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            validate(self.source, self.output)
        self.assertFalse((self.output / "validation.json").exists())

    def test_short_records_are_not_fragment_compared(self):
        self.assertEqual(len(keys("a" * 159)), 1)
        self.assertEqual(len(keys("a" * 160)), 3)


if __name__ == "__main__":
    unittest.main()
