import json
import tempfile
import unittest
from pathlib import Path

from build_candidate_review_holds import collect
from prepare_indiccorpv2_candidate import sha256_file


class CandidateReviewHoldTests(unittest.TestCase):
    def test_merge_and_reject_out_of_range(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = root / "data.jsonl"
            chunks = [{"path": candidate, "records": 3}]
            dirs = []
            for name, entry, count_field, positions in (
                ("privacy", "findings", "records_with_indicators", [1, 2]),
                ("overlap", "matches", "matching_records", [2, 3]),
            ):
                folder = root / name
                folder.mkdir()
                path = folder / "rows.jsonl"
                path.write_text("".join(json.dumps({"candidate_file": str(candidate), "record_number": n}) + "\n"
                                        for n in positions), encoding="utf-8")
                report = {"status": "review-only", "training_ready": False, "source": "samanantar",
                          "candidate_manifest_sha256": "abc", entry: {"file": path.name, "sha256": sha256_file(path)},
                          "counts": {count_field: len(positions)}}
                (folder / "manifest.json").write_text(json.dumps(report), encoding="utf-8")
                dirs.append(folder)
            held, _ = collect("samanantar", chunks, *dirs, "abc")
            self.assertEqual(len(held), 3)
            self.assertEqual(held[(str(candidate), 2)], {"privacy_indicator", "dakshina_heldout_exact_overlap"})
            with self.assertRaises(ValueError):
                collect("samanantar", [{"path": candidate, "records": 2}], *dirs, "abc")


if __name__ == "__main__":
    unittest.main()
