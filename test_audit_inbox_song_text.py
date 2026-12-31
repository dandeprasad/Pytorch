import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from audit_inbox_song_text import audit


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class AuditSongsTests(unittest.TestCase):
    def test_audit_records_flags_and_cross_source_duplicates_without_lyrics(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "input"
            source.mkdir()
            manifest = {"status": "complete_review_only", "training_ready": False}
            text = "తెలుగు పాట"
            for collection, identity in (("wikisource", {"page_id": 1}),
                                         ("annamayya", {"source_row_id": "2"})):
                folder = source / collection
                folder.mkdir()
                row = {**identity, "text": text, "text_sha256": digest(text),
                       "quality_flags": ["manual_quality_and_rights_review_required"]}
                data = json.dumps(row, ensure_ascii=False) + "\n"
                (folder / "songs.jsonl").write_text(data, encoding="utf-8", newline="\n")
                manifest[collection] = {"output_sha256": digest(data), "records": 1}
            (source / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            output = root / "audit.json"
            result = audit(source, output)
            self.assertEqual(len(result["possible_exact_duplicate_groups"]), 1)
            self.assertEqual(len(result["possible_exact_duplicate_groups"][0]["records"]), 2)
            self.assertNotIn(text, output.read_text(encoding="utf-8"))
            self.assertFalse(result["training_ready"])
            with self.assertRaises(FileExistsError):
                audit(source, output)

    def test_rejects_bad_extraction_status(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "manifest.json").write_text('{"status":"failed","training_ready":false}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "review-only"):
                audit(root, root / "audit.json")


if __name__ == "__main__":
    unittest.main()
