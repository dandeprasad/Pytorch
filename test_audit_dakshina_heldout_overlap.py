import io
import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

from audit_dakshina_heldout_overlap import scan_candidate
from prepare_indiccorpv2_candidate import sha256_file


class DakshinaOverlapTests(unittest.TestCase):
    def test_exact_pairs_word_overlap_and_contact_findings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lexicon.jsonl"
            rows = [{"source_line": 1, "fields": ["తెలుగు", "Telugu", "1"]},
                    {"source_line": 2, "fields": ["తెలుగు", "other", "1"]},
                    {"source_line": 3, "fields": ["sample@example.org", "x", "1"]}]
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
            meta = {"output_sha256": sha256_file(path), "counts": {"records": 3}}
            ref = {"set": "lexicon_dev", "line": 2}
            indexes = (defaultdict(list), {("తెలుగు", "telugu"): [ref]}, {"తెలుగు": [ref]})
            overlap, privacy = io.StringIO(), io.StringIO()
            counts = scan_candidate(path, meta, "transliteration_lexicon", indexes, overlap, privacy)
            found = [json.loads(line) for line in overlap.getvalue().splitlines()]
            self.assertEqual(counts["exact_lexicon_pair"], 1)
            self.assertEqual(counts["same_native_lexicon_word"], 2)
            self.assertNotIn("exact_lexicon_pair", found[1]["heldout_matches"])
            self.assertEqual(counts["privacy_records"], 1)
            self.assertNotIn("sample@example.org", privacy.getvalue())

    def test_source_line_must_match_position(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "native.jsonl"
            path.write_text(json.dumps({"source_line": 2, "text": "test"}) + "\n", encoding="utf-8")
            meta = {"output_sha256": sha256_file(path), "counts": {"records": 1}}
            with self.assertRaises(ValueError):
                scan_candidate(path, meta, "native_wikipedia", ({}, {}, {}), io.StringIO(), io.StringIO())


if __name__ == "__main__":
    unittest.main()
