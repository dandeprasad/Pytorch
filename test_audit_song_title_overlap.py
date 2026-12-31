import json
import tempfile
import unittest
from pathlib import Path

from audit_song_title_overlap import audit, sha256_file


class SongTitleOverlapTests(unittest.TestCase):
    def test_title_match_records_only_references(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            titles = ("తెలుగు  శీర్షిక", "తెలుగు శీర్షిక")
            data = ({"title": titles[0], "page_id": 1},
                    {"source_fields": {"Pallavi": titles[1]}, "source_row_id": "2"})
            collections = {}
            for name, row in zip(("wikisource", "annamayya"), data):
                path = root / f"{name}.jsonl"
                path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
                collections[name] = {"input": str(path), "input_sha256": sha256_file(path),
                                     "counts": {"records": 1}}
            prior = root / "audit.json"
            prior.write_text(json.dumps({"status": "review-only", "training_ready": False,
                                         "collections": collections}), encoding="utf-8")
            output = root / "groups.json"
            result = audit(prior, output)
            self.assertEqual(result["counts"], {"matching_title_groups": 1, "cross_collection_groups": 1})
            self.assertNotIn(titles[1], output.read_text(encoding="utf-8"))
            self.assertFalse(result["training_ready"])
            with self.assertRaises(FileExistsError):
                audit(prior, output)


if __name__ == "__main__":
    unittest.main()
