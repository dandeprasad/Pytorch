import json
import tempfile
import unittest
from pathlib import Path

from audit_samanantar_pair_grouping import audit as pair_audit
from audit_samanantar_side_grouping import audit as side_audit
from consolidate_samanantar_groups import Components, build
from prepare_indiccorpv2_candidate import sha256_file


class SamanantarComponentsTests(unittest.TestCase):
    def test_transitive_links_do_not_assign_unlinked_records(self):
        groups = Components(6)
        groups.link(1, 3)
        groups.link(3, 5)
        self.assertEqual(groups.root(1), groups.root(5))
        self.assertEqual(groups.parent[2], -1)
        self.assertEqual(groups.parent[4], -1)

    def test_pair_and_side_evidence_are_combined(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "shard.jsonl"
            target = "a long shared target phrase " * 3
            rows = [{"source": "short", "target": target},
                    {"source": "short", "target": target},
                    {"source": "other", "target": target}]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            source = root / "manifest.json"
            source.write_text(json.dumps({"source_id": "ai4bharat-samanantar", "training_ready": False,
                "shards": [{"output": path.name, "output_sha256": sha256_file(path), "records": 3}],
                "counts": {"records": 3}}), encoding="utf-8")
            inputs = {"pairs": root / "pairs", "sides": root / "sides"}
            pair_audit(source, inputs["pairs"])
            side_audit(source, inputs["sides"])
            output = root / "components"
            report = build(source, inputs, output)
            self.assertEqual(report["counts"]["components"], 1)
            self.assertEqual(report["counts"]["records_in_components"], 3)
            self.assertEqual(len(json.loads((output / "components.jsonl").read_text())["records"]), 3)


if __name__ == "__main__":
    unittest.main()
