import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from audit_arc_exact_overlap import normalize, scan_chunk


class ArcExactOverlapTests(unittest.TestCase):
    def test_scans_fields_and_reports_positions_without_text(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "candidate.jsonl"
            rows = [{"source": "other", "target": "తెలుగు   ప్రశ్న"},
                    {"source": "తెలుగు ప్రశ్న", "target": "different"}]
            path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            counts, found = scan_chunk({"path": path, "sha256": digest, "records": 2,
                                        "format": "jsonl", "fields": ["source", "target"]},
                                       {normalize("తెలుగు ప్రశ్న"): ["test-id"]})
            self.assertEqual(counts["records"], 2)
            self.assertEqual(counts["matching_fields"], 2)
            self.assertEqual([(x["record_number"], x["field"]) for x in found], [(1, "target"), (2, "source")])
            self.assertNotIn("తెలుగు", json.dumps(found, ensure_ascii=False))

    def test_mismatched_hash_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "candidate.txt"
            path.write_text("text\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                scan_chunk({"path": path, "sha256": "0" * 64, "records": 1,
                            "format": "text", "fields": ["text"]}, {})


if __name__ == "__main__":
    unittest.main()
