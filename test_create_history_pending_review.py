import json
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from create_history_pending_review import create_review, load_pending
from prepare_sangraha_documents import sha256_file
from screen_history_telugu_ratio import prepare
from skip_history_pending_passages import record_skip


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


class PendingReviewTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source.parquet"
        self.screened = self.root / "screened"
        self.output = self.root / "review.html"
        self.rows = [
            {"passage_id": "id1", "source_key": "book", "pdf_page_first": 2,
             "pdf_page_last": 3, "words": 7, "script": "mixed",
             "text": "క క ABC <script>alert('unsafe')</script>"},
            {"passage_id": "id2", "source_key": "book", "pdf_page_first": 4,
             "pdf_page_last": 4, "words": 3, "script": "mixed", "text": "క క ABC"},
            {"passage_id": "id3", "source_key": "book", "pdf_page_first": 5,
             "pdf_page_last": 5, "words": 2, "script": "telugu", "text": "తెలుగు"},
        ]
        pq.write_table(pa.Table.from_pylist(self.rows), self.source)
        prepare([self.source], self.screened)

    def test_includes_all_pending_full_escaped_text_and_provenance(self):
        manifest_hash = sha256_file(self.screened / "manifest.json")
        self.assertEqual(create_review(self.screened, self.output), 2)
        report = self.output.read_text(encoding="utf-8")
        parsed = PassageParser()
        parsed.feed(report)
        self.assertEqual(parsed.passages, [self.rows[0]["text"], self.rows[1]["text"]])
        self.assertIn('data-source="source.parquet" data-row="0" data-id="id1"', report)
        self.assertIn("pages 2–3", report)
        self.assertIn("&lt;script&gt;alert(&#x27;unsafe&#x27;)&lt;/script&gt;", report)
        self.assertEqual(report.count("<script>"), 1)
        self.assertIn("Export decisions", report)
        self.assertEqual(sha256_file(self.screened / "manifest.json"), manifest_hash)

    def test_rejects_modified_pending_file_and_existing_output(self):
        self.output.write_text("unchanged", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            create_review(self.screened, self.output)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "unchanged")
        self.output.unlink()
        manifest = json.loads((self.screened / "manifest.json").read_text(encoding="utf-8"))
        pending = self.screened / manifest["files"][0]["outputs"]["pending"]["file"]
        pending.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            create_review(self.screened, self.output)
        self.assertFalse(self.output.exists())

    def test_records_skip_for_exact_pending_rows_without_changing_screened_files(self):
        manifest_before = (self.screened / "manifest.json").read_bytes()
        rows, manifest_hash = load_pending(self.screened)
        output = self.root / "decisions.json"
        with self.assertRaisesRegex(ValueError, "Expected 470"):
            record_skip(self.screened, output, 470)
        self.assertFalse(output.exists())
        self.assertEqual(record_skip(self.screened, output, len(rows)), len(rows))
        data = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(data["manifest_sha256"], manifest_hash)
        self.assertEqual(
            [(entry["source_file"], entry["source_row"], entry["passage_id"], entry["decision"])
             for entry in data["decisions"]],
            [(row["source_file"], row["source_row"], str(row["passage_id"]), "skip")
             for row in rows],
        )
        self.assertEqual((self.screened / "manifest.json").read_bytes(), manifest_before)
        with self.assertRaises(FileExistsError):
            record_skip(self.screened, output, len(rows))


if __name__ == "__main__":
    unittest.main()
