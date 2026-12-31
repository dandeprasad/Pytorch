import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from prepare_wikisource_ebooks_candidate import prepare, sha256_file


class PrepareWikisourceBooksTests(unittest.TestCase):
    def test_recovers_book_provenance_and_flags_non_telugu(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            epub = root / "1.epub"
            first = "తెలుగు పరీక్ష పాఠ్యం ఇక్కడ ఉంటుంది"
            second = "This is a non Telugu line for review"
            with zipfile.ZipFile(epub, "w") as archive:
                archive.writestr("chapter.html", f"<p>{first}</p><p>{second}</p><p>{first}</p>")
            (root / "manifest.csv").write_text("manifest", encoding="utf-8")
            extracted = root / "extracted.txt"
            extracted.write_text(first + "\n" + second + "\n", encoding="utf-8")
            catalog = root / "catalog.json"
            catalog.write_text("{}", encoding="utf-8")
            row = {"file": epub.name, "pageid": "1", "title": "Title", "source": "example",
                   "license_categories": "PD India", "sha256": sha256_file(epub)}
            output = root / "output"
            result = prepare([row], root, extracted, output, 2, catalog)
            kept = json.loads((output / "passages.jsonl").read_text(encoding="utf-8"))
            review = json.loads((output / "review.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(kept["page_id"], "1")
            self.assertEqual(kept["extracted_line"], 1)
            self.assertEqual(review["extracted_line"], 2)
            self.assertIn("without_telugu_block", review["quality_flags"])
            self.assertEqual(result["counts"]["input_rows"], 2)
            self.assertFalse(result["training_ready"])
            with self.assertRaises(FileExistsError):
                prepare([row], root, extracted, output, 2, catalog)

    def test_mismatch_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            epub = root / "1.epub"
            with zipfile.ZipFile(epub, "w") as archive:
                archive.writestr("chapter.html", "<p>some sufficiently long test input</p>")
            extracted = root / "extracted.txt"
            extracted.write_text("different\n", encoding="utf-8")
            row = {"file": epub.name, "pageid": "1", "sha256": sha256_file(epub)}
            with self.assertRaisesRegex(ValueError, "extraction differs"):
                prepare([row], root, extracted, root / "output", 1, root / "catalog.json")


if __name__ == "__main__":
    unittest.main()
