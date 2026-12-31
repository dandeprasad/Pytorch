import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from create_history_ascii_sample import create_sample
from prepare_sangraha_documents import sha256_file
from screen_history_telugu_ratio import prepare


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


class AsciiSampleTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source.parquet"
        self.screened = self.root / "screened"
        self.output = self.root / "sample.html"
        self.rows = [
            {"passage_id": "one", "source_key": "book1", "pdf_page_first": 2,
             "pdf_page_last": 2, "words": 24, "script": "mixed",
             "text": "క" * 100 + " abc" * 21 + " <script>"},
            {"passage_id": "two", "source_key": "book2", "pdf_page_first": 3,
             "pdf_page_last": 4, "words": 55, "script": "mixed",
             "text": "క" * 200 + " abc" * 55},
        ]
        pq.write_table(pa.Table.from_pylist(self.rows), self.source)
        prepare([self.source], self.screened)

    def test_selects_both_buckets_and_preserves_full_escaped_text(self):
        before = sha256_file(self.screened / "manifest.json")
        self.assertEqual(create_sample(self.screened, self.output), 2)
        report = self.output.read_text(encoding="utf-8")
        parser = PassageParser()
        parser.feed(report)
        self.assertEqual(parser.passages, [row["text"] for row in self.rows])
        self.assertIn("zero-based row: 0", report)
        self.assertIn("pages 3–4", report)
        self.assertIn("&lt;<mark>script</mark>&gt;", report)
        self.assertNotIn("<script>", report)
        self.assertEqual(sha256_file(self.screened / "manifest.json"), before)

    def test_refuses_to_overwrite_and_rejects_bad_checksum(self):
        self.output.write_text("unchanged", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            create_sample(self.screened, self.output)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "unchanged")
        self.output.unlink()
        (self.screened / "source-accepted.parquet").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            create_sample(self.screened, self.output)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
