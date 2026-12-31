import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from audit_telugu_csv_sources import audit_source, sha256_file


class CsvAuditTests(unittest.TestCase):
    def audit_rows(self, rows, telugu=True):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "source.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["inputs", "targets"])
            writer.writeheader()
            writer.writerows(rows)
        findings = io.StringIO()
        result = audit_source(
            path, sha256_file(path), len(rows), ["inputs", "targets"],
            ["inputs", "targets"], telugu, findings, "fixture",
        )
        return result, [json.loads(line) for line in findings.getvalue().splitlines()]

    def test_multiline_rows_and_missing_fields_preserve_data_row_positions(self):
        result, findings = self.audit_rows([
            {"inputs": "తెలుగు\nవాక్యం", "targets": "సరే"},
            {"inputs": "తెలుగు\nవాక్యం", "targets": "సరే"},
            {"inputs": "తెలుగు", "targets": ""},
        ])
        self.assertEqual(result["counts"]["records"], 3)
        self.assertEqual(result["all_record_sample_data_rows"], [1, 2, 3])
        self.assertEqual(findings[0]["possible_duplicate_of_data_row"], 1)
        self.assertEqual(findings[1]["data_row"], 3)
        self.assertIn("missing_required_field", findings[1]["flags"])

    def test_romanized_content_is_not_flagged_for_absence_of_telugu(self):
        result, findings = self.audit_rows([{"inputs": "Namaskaram", "targets": "Hello"}], telugu=False)
        self.assertEqual(result["counts"]["records"], 1)
        self.assertEqual(findings, [])

    def test_checksum_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "source.csv"
            path.write_text("inputs,targets\nx,y\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                audit_source(path, "0" * 64, 1, ["inputs", "targets"], ["inputs"], False, io.StringIO(), "x")


if __name__ == "__main__":
    unittest.main()
