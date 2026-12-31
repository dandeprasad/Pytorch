import csv
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from audit_privacy_indicators import indicators, scan_csv


class PrivacyIndicatorTests(unittest.TestCase):
    def test_patterns_and_boundaries(self):
        self.assertEqual(indicators("email example.user@example.org"), ["possible_email"])
        self.assertEqual(indicators("email example.user@example.org."), ["possible_email"])
        self.assertEqual(indicators("call +91 98765-43210"), ["possible_indian_mobile"])
        self.assertEqual(indicators("123456789012 and example@invalid"), [])

    def test_csv_rows_are_referenced_without_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["body", "other"])
                writer.writerow(["ordinary text", ""])
                writer.writerow(["example.user@example.org\n9876543210", ""])
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            meta = {"input": str(path), "input_sha256": digest, "columns_checked": ["body"],
                    "counts": {"records": 2}}
            findings = io.StringIO()
            report = scan_csv("example", meta, findings)
            record = json.loads(findings.getvalue())
            self.assertEqual(report["counts"]["records_with_indicators"], 1)
            self.assertEqual(record["data_row"], 2)
            self.assertEqual(record["fields"]["body"], ["possible_email", "possible_indian_mobile"])
            self.assertNotIn("example.org", findings.getvalue())
            self.assertNotIn("9876543210", findings.getvalue())
            meta["counts"]["records"] = 1
            with self.assertRaises(ValueError):
                scan_csv("example", meta, io.StringIO())


if __name__ == "__main__":
    unittest.main()
