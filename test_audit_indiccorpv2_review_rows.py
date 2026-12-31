import io
import json
import tempfile
import unittest
from pathlib import Path

from audit_arc_exact_overlap import normalize
from audit_indiccorpv2_review_rows import scan_shard
from prepare_indiccorpv2_candidate import quality_flags, sha256_file


class IndicReviewAuditTests(unittest.TestCase):
    def test_scans_only_held_rows_and_reports_invalid_utf8(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.txt"
            rows = ["తెలుగు\n".encode(), "తెలుగు � person@example.org\n".encode(), b"\xff\n"]
            source.write_bytes(b"".join(rows))
            side = root / "review.jsonl"
            side.write_text("".join(json.dumps({"source_line": n, "flags": quality_flags(rows[n - 1])}) + "\n"
                                    for n in (2, 3)), encoding="utf-8")
            meta = {"input": str(source), "input_sha256": sha256_file(source), "review": side.name,
                    "review_sha256": sha256_file(side), "counts": {"input_rows": 3, "review_rows": 2}}
            findings = io.StringIO()
            normalized = normalize(rows[1].decode("utf-8"))
            counts = scan_shard(meta, root, {normalized: [{"set": "wiki_valid", "line": 7}]},
                                {normalized: ["arc-id"]}, findings)
            self.assertEqual(counts["review_rows"], 2)
            self.assertEqual(counts["privacy_records"], 1)
            self.assertEqual(counts["dakshina_exact_records"], 1)
            self.assertEqual(counts["arc_exact_records"], 1)
            self.assertEqual(counts["unscannable_invalid_utf8"], 1)
            self.assertNotIn("person@example.org", findings.getvalue())
            result = json.loads(findings.getvalue().splitlines()[0])
            self.assertEqual(result["dakshina_matches"], [{"set": "wiki_valid", "line": 7}])
            self.assertEqual(result["arc_ids"], ["arc-id"])

    def test_wrong_flags_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.txt"
            source.write_text("text\n", encoding="utf-8")
            side = root / "review.jsonl"
            side.write_text(json.dumps({"source_line": 1, "flags": ["invalid_utf8"]}) + "\n", encoding="utf-8")
            meta = {"input": str(source), "input_sha256": sha256_file(source), "review": side.name,
                    "review_sha256": sha256_file(side), "counts": {"input_rows": 1, "review_rows": 1}}
            with self.assertRaises(ValueError):
                scan_shard(meta, root, {}, {}, io.StringIO())


if __name__ == "__main__":
    unittest.main()
