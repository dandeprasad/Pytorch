import json
import tempfile
import unittest
from pathlib import Path

from audit_samanantar_side_grouping import audit
from prepare_indiccorpv2_candidate import sha256_file


class SamanantarSideTests(unittest.TestCase):
    def test_equal_side_different_partner_and_short_exclusion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "shard.jsonl"
            text = "Example source phrase " * 3
            rows = [{"source": text, "target": "short 1"},
                    {"source": text.upper(), "target": "short 2"}]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"source_id": "ai4bharat-samanantar", "training_ready": False,
                "shards": [{"output": path.name, "output_sha256": sha256_file(path), "records": 2}],
                "counts": {"records": 2}}), encoding="utf-8")
            output = root / "output"
            result = audit(manifest, output)
            self.assertEqual(result["counts"]["source_groups"], 1)
            self.assertEqual(result["counts"]["target_groups"], 0)
            self.assertEqual(result["counts"]["target_short_or_empty"], 2)
            group = json.loads((output / "groups.jsonl").read_text())
            self.assertEqual(group["side"], "source")
            self.assertEqual(len(group["records"]), 2)


if __name__ == "__main__":
    unittest.main()
