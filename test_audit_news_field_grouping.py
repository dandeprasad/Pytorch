import csv
import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from audit_news_field_grouping import audit, scan


class NewsFieldGroupingTests(unittest.TestCase):
    def test_normalized_fields_link_across_rows_and_short_fields_are_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "news.csv"
            text = "News example " * 5
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["inputs", "targets"])
                writer.writerow([text, "short"])
                writer.writerow(["short", text.upper().strip()])
                writer.writerow(["other", "other"])
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with sqlite3.connect(":memory:") as db:
                counts = scan(path, digest, 3, db)
                matches = db.execute(
                    "SELECT row_no, field_no FROM fields ORDER BY row_no, field_no"
                ).fetchall()
                self.assertEqual(matches, [(1, 0), (2, 1)])
                self.assertEqual(counts["short_or_empty_fields"], 4)
                self.assertEqual(db.execute("SELECT COUNT(DISTINCT digest) FROM fields").fetchone()[0], 1)
            with sqlite3.connect(":memory:") as db:
                with self.assertRaises(ValueError):
                    scan(path, digest, 4, db)

    def test_audit_writes_reference_groups_and_closes_temporary_index(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "news.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["inputs", "targets"])
                writer.writerow(["Same text " * 6, "short"])
                writer.writerow(["short", "same text " * 6])
            prior = root / "prior.json"
            prior.write_text(json.dumps({
                "status": "review-only", "training_ready": False,
                "sources": {"surya-telugu-news": {"input": str(path),
                    "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "counts": {"records": 2}}},
            }), encoding="utf-8")
            output = root / "output"
            result = audit(prior, output)
            self.assertEqual(result["counts"]["groups"], 1)
            self.assertEqual(result["counts"]["cross_field_groups"], 1)
            self.assertEqual(json.loads((output / "groups.jsonl").read_text(encoding="utf-8"))["records"],
                             [{"data_row": 1, "field": "inputs"}, {"data_row": 2, "field": "targets"}])


if __name__ == "__main__":
    unittest.main()
