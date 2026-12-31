import json
import tempfile
import unittest
from pathlib import Path

from prepare_annamayya_grouping_review import prepare, sha256_file


def save(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


class PrepareGroupingReviewTests(unittest.TestCase):
    def test_existing_and_new_findings_are_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            parent = root / "parent"
            parent.mkdir()
            rows = [
                {"extracted_line": 1, "source_row_id": "1", "automated_review_flags": []},
                {"extracted_line": 2, "source_row_id": "2", "automated_review_flags": ["old_flag"]},
                {"extracted_line": 3, "source_row_id": "3", "automated_review_flags": []},
            ]
            for name, indices in (("songs.jsonl", (0, 2)), ("review.jsonl", (1,))):
                (parent / name).write_text("".join(json.dumps(rows[i]) + "\n" for i in indices), encoding="utf-8")
            manifest_path = parent / "manifest.json"
            save(manifest_path, {
                "training_ready": False, "source_id": "ieee-annamayya-lyrical",
                "audit_sha256": "prior", "counts": {"input_rows": 3},
                "outputs": {name: {"sha256": sha256_file(parent / name)} for name in ("songs.jsonl", "review.jsonl")},
                "source_url": "source", "dataset_doi": "doi", "dataset_citation_authors": ["author"],
                "dataset_license": "license", "dataset_license_url": "url", "credited_upstream_source": "upstream",
            })
            save(parent / "validation.json", {"status": "passed", "manifest_sha256": sha256_file(manifest_path)})
            audit = root / "audit.json"
            save(audit, {"training_ready": False, "prior_audit_sha256": "prior", "matching_title_groups": [
                {"records": [{"collection": "annamayya", "extracted_line": 1, "source_id": "1"},
                             {"collection": "annamayya", "extracted_line": 2, "source_id": "2"}]},
            ]})
            validation = root / "audit-validation.json"
            save(validation, {"status": "passed", "audit_sha256": sha256_file(audit)})
            output = root / "output"
            result = prepare(parent, audit, validation, output)
            self.assertEqual(result["counts"]["candidate_rows"], 1)
            self.assertEqual(result["counts"]["review_rows"], 2)
            self.assertEqual(result["counts"]["matching_normalized_title"], 2)
            reviewed = [json.loads(line) for line in (output / "review.jsonl").read_text().splitlines()]
            self.assertEqual(reviewed[1]["automated_review_flags"], ["old_flag", "matching_normalized_title"])
            with self.assertRaises(FileExistsError):
                prepare(parent, audit, validation, output)


if __name__ == "__main__":
    unittest.main()
