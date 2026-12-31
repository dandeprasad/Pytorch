import json
import tempfile
import unittest
from pathlib import Path

from audit_ebook_split_feasibility import best_small_partition, inspect
from prepare_indiccorpv2_candidate import sha256_file


class BookSplitFeasibilityTests(unittest.TestCase):
    def test_book_boundaries_constrain_ratio(self):
        result = best_small_partition([90, 5, 5])
        self.assertEqual(result["counts_for_one_best_partition"], [90, 5, 5])
        self.assertAlmostEqual(result["minimum_maximum_deviation_percentage_points"], 0)
        uneven = best_small_partition([80, 10, 10])
        self.assertAlmostEqual(uneven["minimum_maximum_deviation_percentage_points"], 10)

    def test_incomplete_or_large_group_sets_not_claimed_optimal(self):
        self.assertIsNone(best_small_partition([90, 10]))
        self.assertIsNone(best_small_partition([1] * 11))

    def test_quality_and_indexed_holds_are_deduplicated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, holds = root / "source", root / "holds"
            source.mkdir()
            holds.mkdir()
            rows = {
                "passages.jsonl": [{"book_id": "a", "quality_flags": [], "text": "secret"},
                                   {"book_id": "b", "quality_flags": [], "text": "secret"}],
                "review.jsonl": [{"book_id": "a", "quality_flags": ["flag"], "text": "secret"}],
            }
            for name, items in rows.items():
                (source / name).write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
            manifest = source / "manifest.json"
            manifest.write_text(json.dumps({"training_ready": False, "counts": {"kept_rows": 2, "review_rows": 1},
                                            "outputs": {name: {"sha256": sha256_file(source / name)} for name in rows}}),
                                encoding="utf-8")
            hold = holds / "review.jsonl"
            hold.write_text(json.dumps({"candidate_file": str(source / "review.jsonl"),
                                        "record_number": 1, "reasons": ["privacy_indicator"]}) + "\n",
                            encoding="utf-8")
            (holds / "manifest.json").write_text(json.dumps({
                "training_ready": False, "candidate_manifest_sha256": sha256_file(manifest),
                "counts": {"held_records": 1}, "review": {"file": hold.name, "sha256": sha256_file(hold)}}),
                encoding="utf-8")
            result = inspect(manifest, holds, "book_id")
            self.assertEqual(result["directly_held_records"], 1)
            self.assertEqual(result["unheld_records"], 2)
            self.assertNotIn("secret", json.dumps(result))


if __name__ == "__main__":
    unittest.main()
