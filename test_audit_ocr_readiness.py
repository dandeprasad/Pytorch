import unittest

from audit_ocr_readiness import document_flags


class OcrReadinessTests(unittest.TestCase):
    def test_complete_recorded_pages_are_not_flagged(self):
        flags, counts = document_flags({
            "source_exists": True, "expected_pages": 2, "available_pages": 2,
            "pages": [{"page_number": 1, "status": "text"}, {"page_number": 2, "status": "ocr"}],
            "source_status": "complete",
        })
        self.assertEqual(flags, [])
        self.assertEqual(counts["text"], 1)

    def test_missing_source_and_page_errors_are_reported(self):
        flags, _ = document_flags({
            "source_exists": False, "expected_pages": 3, "available_pages": 2,
            "pages": [{"page_number": 1, "status": "error"}, {"page_number": 2, "status": "ocr_empty"}],
            "source_status": "in_progress",
        })
        self.assertEqual(flags, ["source_file_missing", "missing_page_records", "error_pages",
                                 "empty_pages", "source_incomplete"])

    def test_unknown_expected_page_count_is_not_treated_as_complete(self):
        flags, _ = document_flags({
            "source_exists": True, "expected_pages": None, "available_pages": 0,
            "pages": [], "source_status": None,
        })
        self.assertEqual(flags, ["unknown_expected_page_count"])


if __name__ == "__main__":
    unittest.main()
