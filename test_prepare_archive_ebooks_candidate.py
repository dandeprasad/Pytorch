import json
import tempfile
import unittest
from pathlib import Path

from prepare_archive_ebooks_candidate import prepare, sha256_file


class PrepareArchiveBooksTests(unittest.TestCase):
    def test_recovers_line_provenance_without_losing_review_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.txt"
            first = "తెలుగు పరీక్ష పాఠ్యం ఇక్కడ ఉంటుంది"
            second = "This is a non Telugu line for review"
            source.write_text(first + "\n" + second + "\n" + first + "\n", encoding="utf-8")
            extracted = root / "shard-00000.txt"
            extracted.write_text(first + "\n" + second + "\n", encoding="utf-8")
            catalog = root / "catalog.json"
            catalog.write_text("{}", encoding="utf-8")
            row = {"path": str(source), "identifier": "one", "title": "Title",
                   "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
                   "sha256": sha256_file(source)}
            output = root / "output"
            result = prepare([row], [extracted], output, 2, catalog)
            kept = json.loads((output / "passages.jsonl").read_text(encoding="utf-8"))
            review = json.loads((output / "review.jsonl").read_text(encoding="utf-8"))
            self.assertEqual((kept["identifier"], kept["source_line"]), ("one", 1))
            self.assertEqual((review["extracted_line"], review["source_line"]), (2, 2))
            self.assertIn("without_telugu_block", review["quality_flags"])
            self.assertEqual(result["counts"]["input_rows"], 2)
            self.assertFalse(result["training_ready"])
            with self.assertRaises(FileExistsError):
                prepare([row], [extracted], output, 2, catalog)

    def test_extraction_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.txt"
            source.write_text("this is a sufficiently long input line\n", encoding="utf-8")
            extracted = root / "extracted.txt"
            extracted.write_text("different\n", encoding="utf-8")
            row = {"path": str(source), "identifier": "one", "sha256": sha256_file(source)}
            with self.assertRaisesRegex(ValueError, "extraction differs"):
                prepare([row], [extracted], root / "output", 1, root / "catalog.json")


if __name__ == "__main__":
    unittest.main()
