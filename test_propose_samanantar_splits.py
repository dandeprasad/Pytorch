import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from prepare_indiccorpv2_candidate import sha256_file
from propose_samanantar_splits import propose, validate


def save(path, value):
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


class SamanantarSplitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.candidate, self.groups, self.holds = [root / name for name in ("candidate", "groups", "holds")]
        for path in (self.candidate, self.groups, self.holds):
            path.mkdir()
        shards = []
        for name in ("a.jsonl", "b.jsonl"):
            path = self.candidate / name
            path.write_text("{}\n" * 3, encoding="utf-8")
            shards.append({"output": name, "records": 3, "output_sha256": sha256_file(path)})
        self.source = self.candidate / "manifest.json"
        save(self.source, {"source_id": "ai4bharat-samanantar", "training_ready": False,
                           "license": "CC-BY-NC-4.0", "counts": {"records": 6}, "shards": shards,
                           "raw_files_verified_against_historical_checksums": [{"path": str(root / "train-0.parquet")}]})
        save(self.candidate / "validation.json", {"status": "verified", "validated_records": 6})
        common = {"training_ready": False, "candidate_manifest_sha256": sha256_file(self.source)}
        group_file = self.groups / "components.jsonl"
        group_file.write_text(
            json.dumps({"records": [{"shard": "a.jsonl", "line": 1}, {"shard": "a.jsonl", "line": 2}]}) + "\n" +
            json.dumps({"records": [{"shard": "b.jsonl", "line": 1}, {"shard": "b.jsonl", "line": 2}]}) + "\n",
            encoding="utf-8")
        save(self.groups / "manifest.json", {**common, "inputs": {}, "counts": {"components": 2,
                                                                                 "records_in_components": 4},
                                              "components": {"file": group_file.name,
                                                             "sha256": sha256_file(group_file)}})
        hold_file = self.holds / "review.jsonl"
        save(hold_file, {"candidate_file": str(self.candidate / "a.jsonl"), "record_number": 1,
                         "reasons": ["heldout"]})
        save(self.holds / "manifest.json", {**common, "audit_reports": {}, "counts": {"held_records": 1},
                                            "review": {"file": hold_file.name, "sha256": sha256_file(hold_file)}})
        self.arc = root / "arc.json"
        save(self.arc, {**common, "counts": {"records": 6, "matching_fields": 0}})
        self.output = root / "output"
        self.args = (self.source, self.groups, self.holds, self.arc, self.output)

    def test_group_holds_and_official_train_provenance(self):
        result = propose(*self.args)
        self.assertEqual(result["counts"]["held_for_review"], 2)
        self.assertIn("train-labeled", result["source_partition"])
        a = pq.read_table(self.output / result["outputs"][0]["file"]).column("assignment").to_pylist()
        b = pq.read_table(self.output / result["outputs"][1]["file"]).column("assignment").to_pylist()
        self.assertEqual(a[:2], [3, 3])
        self.assertEqual(b[0], b[1])
        validation = validate(*self.args)
        self.assertEqual(validation["eligible_records"], 4)

    def test_detects_tampered_group_assignment(self):
        result = propose(*self.args)
        path = self.output / result["outputs"][0]["file"]
        pq.write_table(pa.table({"assignment": pa.array([3, 0, 0], type=pa.uint8())}), path)
        result["outputs"][0]["sha256"] = sha256_file(path)
        save(self.output / "manifest.json", result)
        with self.assertRaises(ValueError):
            validate(*self.args)
        self.assertFalse((self.output / "validation.json").exists())

    def test_rejects_non_train_source(self):
        source = json.loads(self.source.read_text(encoding="utf-8"))
        source["raw_files_verified_against_historical_checksums"][0]["path"] = "test-0.parquet"
        save(self.source, source)
        with self.assertRaises(ValueError):
            propose(*self.args)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
