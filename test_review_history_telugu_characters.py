import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from prepare_sangraha_documents import sha256_file
from review_history_telugu_characters import create_review


class PassageParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.in_pre = False
        self.passages = []

    def handle_starttag(self, tag, attrs):
        if tag == "pre":
            self.in_pre = True
            self.passages.append("")

    def handle_endtag(self, tag):
        if tag == "pre":
            self.in_pre = False

    def handle_data(self, data):
        if self.in_pre:
            self.passages[-1] += data


class ReviewHistoryTeluguCharactersTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source.parquet"
        self.output = self.root / "review.html"
        self.rows = [
            {"passage_id": "one", "source_key": "book", "pdf_page_first": 2,
             "pdf_page_last": 3, "words": 4, "script": "latin",
             "text": "English తెలుగు <script>alert('x')</script>\nend"},
            {"passage_id": "two", "source_key": "book", "pdf_page_first": 4,
             "pdf_page_last": 4, "words": 2, "script": "latin", "text": "English only"},
        ]
        pq.write_table(pa.Table.from_pylist(self.rows), self.source)
        self.digest = sha256_file(self.source)

    def test_selects_complete_original_with_escaped_html_and_provenance(self):
        self.assertEqual(create_review(self.source, self.digest, self.output), 1)
        report = self.output.read_text(encoding="utf-8")
        parsed = PassageParser()
        parsed.feed(report)
        self.assertEqual(parsed.passages, [self.rows[0]["text"]])
        self.assertIn("zero-based source row: 0", report)
        self.assertIn("pages 2–3", report)
        self.assertIn("&lt;script&gt;", report)
        self.assertNotIn("<script>", report)
        self.assertEqual(sha256_file(self.source), self.digest)

    def test_rejects_bad_checksum_and_existing_output(self):
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            create_review(self.source, "bad", self.output)
        self.assertFalse(self.output.exists())
        self.output.write_text("unchanged", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            create_review(self.source, self.digest, self.output)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "unchanged")


if __name__ == "__main__":
    unittest.main()
