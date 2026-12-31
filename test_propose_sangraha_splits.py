import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from prepare_indiccorpv2_candidate import sha256_file
from propose_sangraha_splits import propose
from validate_sangraha_splits import validate


def save(path, value):
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


class SangrahaSplitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.candidate = root / "candidate"
        self.candidate.mkdir()
        files = []
        for name, count in (("a.parquet", 3), ("b.parquet", 3)):
            path = self.candidate / name
            pq.write_table(pa.table({"text": ["value"] * count}), path)
            files.append({"output_file": name, "output_rows": count, "output_sha256": sha256_file(path)})
        self.source = self.candidate / "manifest.json"
        save(self.source, {"source_id": "ai4bharat-sangraha-synthetic-telugu", "training_ready": False,
                           "files": files, "counts": {"kept_rows": 6}})
        self.groups, self.quality, self.privacy, self.dak = [root / name for name in
                                                            ("groups", "quality", "privacy", "dak")]
        for path in (self.groups, self.quality, self.privacy, self.dak):
            path.mkdir()
        common = {"training_ready": False, "candidate_manifest_sha256": sha256_file(self.source),
                  "counts": {"records": 6}}
        components = self.groups / "components.jsonl"
        components.write_text(
            json.dumps({"records": [{"shard": "a.parquet", "row": 1}, {"shard": "a.parquet", "row": 2}]}) + "\n" +
            json.dumps({"records": [{"shard": "b.parquet", "row": 1}, {"shard": "b.parquet", "row": 2}]}) + "\n",
            encoding="utf-8")
        save(self.groups / "manifest.json", {**common, "counts": {"records": 6, "components": 2,
                                                                    "records_in_components": 4},
                                            "outputs": {"components.jsonl": {"file": components.name,
                                                                             "sha256": sha256_file(components)}}})
        save(self.groups / "validation.json", {"status": "verified-review-constraints-only",
                                               "grouping_manifest_sha256": sha256_file(self.groups / "manifest.json")})
        quality = self.quality / "findings.jsonl"
        save(quality, {"candidate_shard": "a.parquet", "candidate_row": 0, "flags": ["flag"]})
        save(self.quality / "manifest.json", {**common, "counts": {"records": 6, "records_with_findings": 1},
                                              "findings": {"file": quality.name, "sha256": sha256_file(quality)}})
        privacy = self.privacy / "findings.jsonl"
        save(privacy, {"candidate_file": str(self.candidate / "a.parquet"), "record_number": 3,
                       "fields": {"text": ["possible_email"]}})
        save(self.privacy / "manifest.json", {**common, "counts": {"records": 6, "records_with_indicators": 1},
                                              "findings": {"file": privacy.name, "sha256": sha256_file(privacy)}})
        self.arc = root / "arc.json"
        save(self.arc, {**common, "counts": {"records": 6, "matching_fields": 0}})
        save(self.dak / "manifest.json", {**common, "counts": {"records": 6, "matching_records": 0}})
        self.output = root / "output"
        self.args = (self.source, self.groups, self.quality, self.privacy, self.arc, self.dak, self.output)

    def test_holds_propagate_and_component_stays_together(self):
        report = propose(*self.args)
        self.assertEqual(report["counts"]["held_for_review"], 3)
        a = pq.read_table(self.output / report["outputs"][0]["file"]).column("assignment").to_pylist()
        b = pq.read_table(self.output / report["outputs"][1]["file"]).column("assignment").to_pylist()
        self.assertEqual(a, [3, 3, 3])
        self.assertEqual(b[0], b[1])
        self.assertNotEqual(b[0], 3)
        result = validate(*self.args)
        self.assertEqual(result["eligible_records"], 3)
        with self.assertRaises(FileExistsError):
            propose(*self.args)

    def test_validation_catches_tampered_assignment_even_if_checksum_is_updated(self):
        report = propose(*self.args)
        path = self.output / report["outputs"][0]["file"]
        pq.write_table(pa.table({"assignment": pa.array([3, 0, 3], type=pa.uint8())}), path)
        report["outputs"][0]["sha256"] = sha256_file(path)
        save(self.output / "manifest.json", report)
        with self.assertRaises(ValueError):
            validate(*self.args)
        self.assertFalse((self.output / "validation.json").exists())

    def test_heldout_overlap_prevents_proposal(self):
        common = {"training_ready": False, "candidate_manifest_sha256": sha256_file(self.source),
                  "counts": {"records": 6, "matching_records": 1}}
        save(self.dak / "manifest.json", common)
        with self.assertRaises(ValueError):
            propose(*self.args)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
