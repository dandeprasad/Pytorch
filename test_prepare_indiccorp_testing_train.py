import json
import tempfile
import unittest
from pathlib import Path

from audit_indiccorp_content_groups import audit, validate as validate_groups
from prepare_indiccorpv2_candidate import sha256_file
from prepare_indiccorp_testing_train import prepare, validate


def save(path, value):
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


class IndicCorpTestingTrainTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        candidate = root / "candidate"
        candidate.mkdir()
        self.source = candidate / "manifest.json"
        self.groups = root / "groups"
        self.holds = root / "holds"
        self.holds.mkdir()
        self.arc = root / "arc.json"
        self.output = root / "testing"
        self.shard = candidate / "shard.txt"
        self.rows = ["a" * 80 + "b" * 100, "a" * 80 + "c" * 100, "kept testing row"]
        self.shard.write_text("\n".join(self.rows) + "\n", encoding="utf-8")
        counts = {"kept_rows": 3, "review_rows": 1}
        save(self.source, {"source_id": "ai4bharat-indiccorpv2", "training_ready": False,
                           "license": "CC0 dataset claim", "counts": counts,
                           "shards": [{"output": self.shard.name, "output_sha256": sha256_file(self.shard),
                                       "counts": {"kept_rows": 3}}]})
        save(candidate / "validation.json", {"status": "passed", "training_ready": False,
                                               "manifest_sha256": sha256_file(self.source), "counts": counts})
        audit(self.source, self.groups)
        validate_groups(self.source, self.groups)
        hold_path = self.holds / "review.jsonl"
        save(hold_path, {"candidate_file": str(self.shard), "record_number": 1, "reasons": ["privacy_indicator"]})
        save(self.holds / "manifest.json", {"training_ready": False,
             "candidate_manifest_sha256": sha256_file(self.source), "audit_reports": {},
             "counts": {"held_records": 1}, "review": {"file": hold_path.name, "sha256": sha256_file(hold_path)}})
        save(self.arc, {"training_ready": False, "candidate_manifest_sha256": sha256_file(self.source),
                        "counts": {"records": 3, "matching_fields": 0}})
        self.args = (self.source, self.groups, self.holds, self.arc, self.output)

    def test_training_output_excludes_direct_and_linked_holds(self):
        result = prepare(*self.args)
        self.assertEqual(result["counts"], {"input_rows": 3, "train_rows": 1, "held_rows": 2})
        self.assertEqual(result["linked_held_rows"], 1)
        self.assertEqual((self.output / "shard.txt").read_text(encoding="utf-8"), self.rows[2] + "\n")
        self.assertEqual(validate(*self.args)["counts"], result["counts"])

    def test_tampered_training_content_rejected(self):
        report = prepare(*self.args)
        target = self.output / "shard.txt"
        target.write_text(self.rows[0] + "\n", encoding="utf-8")
        report["outputs"][0]["train_sha256"] = sha256_file(target)
        save(self.output / "manifest.json", report)
        with self.assertRaises(ValueError):
            validate(*self.args)
        self.assertFalse((self.output / "validation.json").exists())

    def test_candidate_changed_before_preparation_is_rejected(self):
        self.shard.write_text("changed\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            prepare(*self.args)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
