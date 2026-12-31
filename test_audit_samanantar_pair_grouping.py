import json
import tempfile
import unittest
from pathlib import Path

from audit_samanantar_pair_grouping import audit, pair_digest
from prepare_indiccorpv2_candidate import sha256_file


class SamanantarPairTests(unittest.TestCase):
    def test_pair_boundaries_and_empty_fields(self):
        self.assertNotEqual(pair_digest("ab", "c"), pair_digest("a", "bc"))
        self.assertEqual(pair_digest(" A ", "B"), pair_digest("a", "b"))
        self.assertIsNone(pair_digest("", "b"))

    def test_duplicate_pairs_across_shards_are_grouped(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shards = []
            for i, rows in enumerate(([("one", "two"), ("one", "other")],
                                      [(" ONE ", "TWO"), ("", "value")])):
                path = root / f"shard-{i}.jsonl"
                path.write_text("".join(json.dumps({"source": a, "target": b}) + "\n" for a, b in rows),
                                encoding="utf-8")
                shards.append({"output": path.name, "output_sha256": sha256_file(path), "records": len(rows)})
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"source_id": "ai4bharat-samanantar", "training_ready": False,
                                            "shards": shards, "counts": {"records": 4}}), encoding="utf-8")
            output = root / "groups"
            report = audit(manifest, output)
            self.assertEqual(report["counts"]["groups"], 1)
            self.assertEqual(report["counts"]["records_in_groups"], 2)
            self.assertEqual(report["counts"]["empty_side"], 1)
            refs = json.loads((output / "groups.jsonl").read_text())["records"]
            self.assertEqual(refs, [{"shard": "shard-0.jsonl", "line": 1},
                                    {"shard": "shard-1.jsonl", "line": 1}])
            with self.assertRaises(FileExistsError):
                audit(manifest, output)


if __name__ == "__main__":
    unittest.main()
