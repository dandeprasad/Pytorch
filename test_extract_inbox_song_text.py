import json
import tempfile
import unittest
from pathlib import Path

import extract_inbox_song_text as extraction


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


class SongExtractionTests(unittest.TestCase):
    def test_wikitext_preserves_line_breaks_and_discards_category_links(self):
        source = "{{header|unused}}[[Category:Example]]<div>First<br>Second</div>"
        text, flags = extraction.extract_wikitext(source)
        self.assertEqual(text, "First\nSecond")
        self.assertIn("templates_not_expanded_review_source", flags)
        self.assertNotIn("Category", text)

    def test_ieee_preserves_row_ids_fields_and_flags_missing_verses(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            columns = {name: {"0": None, "2": None} for name in extraction.SONG_COLUMNS}
            columns["Pallavi"] = {"0": "Title\nfirst", "2": "Other"}
            columns["Charanam1"]["0"] = "Verse"
            columns["author"] = {"0": "Author", "2": "Author"}
            save_json(source / "input.json", columns)
            save_json(source / "manifest.json", {
                "status": "complete_review_only", "file": "input.json", "record_count": 2,
                "sha256": extraction.sha256_file(source / "input.json"), "source_url": "https://example.test/",
            })
            summary = extraction.extract_ieee(source, root / "output")
            rows = [json.loads(line) for line in (root / "output" / "songs.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["source_row_id"] for row in rows], ["0", "2"])
            self.assertEqual(rows[0]["text"], "Title\nfirst\n\nVerse")
            self.assertEqual(rows[0]["source_fields"]["Charanam1"], "Verse")
            self.assertIn("no_nonempty_charanam", rows[1]["quality_flags"])
            self.assertEqual(summary["quality_flags"]["no_nonempty_charanam"], 1)

    def test_ieee_rejects_misaligned_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            columns = {name: {"0": "text"} for name in extraction.SONG_COLUMNS}
            columns["Charanam2"] = {"1": "text"}
            save_json(source / "input.json", columns)
            save_json(source / "manifest.json", {
                "status": "complete_review_only", "file": "input.json", "record_count": 1,
                "sha256": extraction.sha256_file(source / "input.json"),
            })
            with self.assertRaisesRegex(ValueError, "misaligned"):
                extraction.extract_ieee(source, Path(directory) / "output")

    def test_wikisource_validates_provenance_and_extracts_page(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            text = "[[Category:Example]]<poem>Line 1\nLine 2</poem>"
            response = source / "wikisource" / "api-responses" / "revisions-001.json"
            save_json(response, {"query": {"pages": [{
                "pageid": 10, "revisions": [{"revid": 20, "slots": {"main": {"content": text}}}]
            }]}})
            row = {
                "page_id": 10, "revision_id": 20, "title": "Title", "collections": ["Example"],
                "source_url": "https://example.test/page", "revision_url": "https://example.test/rev",
                "history_url": "https://example.test/history", "raw_response": "api-responses/revisions-001.json",
                "wikitext_sha256": extraction.sha256_text(text),
            }
            index = source / "wikisource" / "page-index.jsonl"
            index.write_text(json.dumps(row) + "\n", encoding="utf-8")
            save_json(source / "manifest.json", {
                "status": "complete_review_only",
                "wikisource": {"index_sha256": extraction.sha256_file(index), "listed_pages": 1, "per_collection": {"Example": 1}},
                "api_responses": [{"file": "wikisource/api-responses/revisions-001.json", "sha256": extraction.sha256_file(response)}],
            })
            summary = extraction.extract_wikisource(source, Path(directory) / "output")
            result = json.loads((Path(directory) / "output" / "songs.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(result["text"], "Line 1\nLine 2")
            self.assertEqual(result["revision_id"], 20)
            self.assertEqual(summary["records"], 1)
            response.write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                extraction.extract_wikisource(source, Path(directory) / "second-output")


if __name__ == "__main__":
    unittest.main()
