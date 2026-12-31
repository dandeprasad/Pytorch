import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from prepare_indiccorpv2_candidate import sha256_file
from propose_dakshina_split_references import propose, validate


def save(path, value):
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


class DakshinaBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        candidate = root / "candidate"
        candidate.mkdir()
        v1 = root / "v1.json"
        save(v1, {"source_id": "google-dakshina", "split": "train", "training_ready": False,
                  "datasets": {"native_wikipedia": {"source": {"path": "wiki.train.text"}},
                               "transliteration_lexicon": {"source": {"path": "lexicon.train.tsv"}}}})
        heldout = root / "valid.txt"
        heldout.write_text("held-out\n", encoding="utf-8")
        audit = root / "audit.json"
        save(audit, {"training_ready": False, "candidate_manifest_sha256": sha256_file(v1),
                     "heldout": {"wiki_valid": {"path": str(heldout), "sha256": sha256_file(heldout),
                                                "historical_checksum_verified": False}}})
        native = candidate / "native.jsonl"
        native.write_text("".join(json.dumps({"source_line": number, "quality_flags": flags}) + "\n"
                                  for number, flags in ((1, []), (2, ["replacement"]), (4, []))),
                          encoding="utf-8")
        lex = candidate / "lex.jsonl"
        lex.write_text("".join(json.dumps({"source_line": n, "quality_flags": []}) + "\n" for n in (1, 2)),
                       encoding="utf-8")
        review = candidate / "review.jsonl"
        save(review, {"candidate": "native_wikipedia", "v1_line": 3, "reasons": ["heldout_exact_overlap"]})
        native_counts = {"input_records": 4, "candidate_records": 3, "review_records": 1}
        lex_counts = {"input_records": 2, "candidate_records": 2, "review_records": 0}
        self.source = candidate / "manifest.json"
        save(self.source, {"source_id": "google-dakshina", "split": "train", "training_ready": False,
                           "license": "CC-BY-SA-4.0", "source_manifest": str(v1),
                           "source_manifest_sha256": sha256_file(v1), "overlap_audit": str(audit),
                           "overlap_audit_sha256": sha256_file(audit),
                           "datasets": {"native_wikipedia": {"output": native.name, "output_sha256": sha256_file(native),
                                                              "counts": native_counts},
                                        "transliteration_lexicon": {"output": lex.name, "output_sha256": sha256_file(lex),
                                                                    "counts": lex_counts}},
                           "review": {"file": review.name, "sha256": sha256_file(review), "records": 1}})
        save(candidate / "validation.json", {"status": "passed", "candidate_manifest_sha256": sha256_file(self.source),
                                             "counts": {"native_wikipedia": {"input": 4, "kept": 3, "review": 1},
                                                        "transliteration_lexicon": {"input": 2, "kept": 2, "review": 0}}})
        self.output = root / "output"
        self.args = (self.source, self.output)

    def test_quality_hold_and_official_heldout_reference(self):
        result = propose(*self.args)
        native = result["datasets"]["native_wikipedia"]
        self.assertEqual(native["proposed_source_train"], 2)
        self.assertEqual(native["held_for_quality_review"], 1)
        self.assertEqual(native["earlier_held_v1_references"], 1)
        self.assertIn("wiki_valid", result["selected_heldout_source_files"])
        self.assertEqual(validate(*self.args)["heldout_files_checked"], 1)

    def test_tampered_assignment_rejected(self):
        result = propose(*self.args)
        native = result["datasets"]["native_wikipedia"]
        path = self.output / native["assignments"]
        pq.write_table(pa.table({"assignment": pa.array([0, 0, 0], type=pa.uint8())}), path)
        native["assignments_sha256"] = sha256_file(path)
        save(self.output / "manifest.json", result)
        with self.assertRaises(ValueError):
            validate(*self.args)
        self.assertFalse((self.output / "validation.json").exists())

    def test_heldout_file_change_blocks_proposal(self):
        audit = json.loads((self.source.parent.parent / "audit.json").read_text(encoding="utf-8"))
        Path(audit["heldout"]["wiki_valid"]["path"]).write_text("changed\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            propose(*self.args)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
