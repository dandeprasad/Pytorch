import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from prepare_annamayya_candidate import prepare, sha256_file


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


class PrepareAnnamayyaTests(unittest.TestCase):
    def fixture(self, root):
        extraction = root / "extracted"
        (extraction / "annamayya").mkdir(parents=True)
        original = root / "original.json"
        original.write_text("original", encoding="utf-8")
        rows = []
        for number in range(1, 5):
            text = f"తెలుగు {number}"
            rows.append({"source_row_id": str(number), "text": text,
                         "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                         "source_fields": {"author": "author"},
                         "quality_flags": ["manual_quality_and_rights_review_required"]})
        source = extraction / "annamayya" / "songs.jsonl"
        source.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
        manifest_path = extraction / "manifest.json"
        write_json(manifest_path, {"status": "complete_review_only", "training_ready": False,
                   "annamayya": {"records": 4, "output_sha256": sha256_file(source),
                                 "source_file": str(original), "source_file_sha256": sha256_file(original)}})
        audit = root / "audit.json"
        write_json(audit, {
            "status": "review-only", "training_ready": False,
            "extraction_manifest_sha256": sha256_file(manifest_path),
            "collections": {"annamayya": {"input_sha256": sha256_file(source),
                                           "counts": {"records": 4, "records_with_findings": 1}}},
            "findings": [{"collection": "annamayya", "extracted_line": 2,
                          "source_id": "2", "flags": ["no_nonempty_charanam"]}],
            "possible_exact_duplicate_groups": [{"records": [
                {"collection": "annamayya", "extracted_line": 3, "source_id": "3"},
                {"collection": "annamayya", "extracted_line": 4, "source_id": "4"},
            ]}],
        })
        return extraction, audit, original

    def test_separates_flagged_and_duplicate_records_without_losing_source_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            extraction, audit, _ = self.fixture(root)
            output = root / "candidate"
            manifest = prepare(extraction, audit, output)
            self.assertEqual(manifest["counts"]["candidate_rows"], 1)
            self.assertEqual(manifest["counts"]["review_rows"], 3)
            self.assertFalse(manifest["training_ready"])
            retained = json.loads((output / "songs.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(retained["source_fields"]["author"], "author")
            self.assertEqual(retained["quality_flags"], ["manual_quality_and_rights_review_required"])
            with self.assertRaises(FileExistsError):
                prepare(extraction, audit, output)

    def test_fails_if_original_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            extraction, audit, original = self.fixture(root)
            original.write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Original song file checksum mismatch"):
                prepare(extraction, audit, root / "candidate")


if __name__ == "__main__":
    unittest.main()
