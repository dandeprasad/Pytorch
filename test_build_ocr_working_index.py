import unittest
from pathlib import Path

from build_ocr_working_index import disposition, page_database


class OcrWorkingIndexTests(unittest.TestCase):
    def test_empty_pages_are_excluded_and_other_findings_hold_pages(self):
        self.assertEqual(disposition("empty", ["empty_pages"]), "excluded_empty")
        self.assertEqual(disposition("ocr_empty", ["source_file_missing"]), "excluded_empty")
        self.assertEqual(disposition("text", ["empty_pages"]), "working_index")
        self.assertEqual(disposition("text", ["error_pages"]), "held_for_review")
        self.assertEqual(disposition("error", []), "held_for_review")

    def test_ebook_page_is_mapped_to_its_assigned_database(self):
        document = {"id": "test", "kind": "Ebooks",
                    "parts": [(1, 2, Path("one")), (3, 5, Path("two"))]}
        self.assertEqual(page_database(document, 3), Path("two"))
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            page_database(document, 6)


if __name__ == "__main__":
    unittest.main()
