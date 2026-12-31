import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from translate_history_remaining_english import open_checkpoint, review_html, select_phrases, translate_rows


class Tokenizer:
    def encode(self, text, out_type):
        return [text]

    def decode(self, tokens):
        return tokens[0]


class Translator:
    def translate_batch(self, tokens, **kwargs):
        return [SimpleNamespace(hypotheses=[["<translated>"]]) for _ in tokens]


class RemainingEnglishTest(unittest.TestCase):
    def test_selects_likely_phrase_but_leaves_short_noise_and_prior_pending(self):
        pending = "The old text of the book remains here."
        original = "తెలుగు in the old book! Hampi ruins. " + pending
        start = original.index(pending)
        row = {
            "text": original, "translated_text": original,
            "translation_segments": [{
                "start": start, "end": start + len(pending), "original": pending,
                "translation": None, "status": "pending_truncated_output",
            }],
            "passage_id": "id", "source_key": "book", "pdf_page_first": 2,
            "pdf_page_last": 2, "source_file": "raw", "source_row": 1,
        }
        selected = select_phrases(row)
        self.assertEqual([item["original"] for item in selected], ["in the old book"])
        output, unique = translate_rows([row], Tokenizer(), Translator())
        self.assertEqual(unique, 1)
        self.assertEqual(output[0]["text"], original)
        self.assertEqual(output[0]["previous_translated_text"], original)
        self.assertEqual(output[0]["translated_text"],
                         "తెలుగు <translated>! Hampi ruins. " + pending)
        self.assertEqual(output[0]["translation_segments"], row["translation_segments"])
        self.assertEqual(output[0]["followup_segments"][0]["status"], "translated_unreviewed")
        page = review_html(output, {"passages": 1, "selected_spans": 1, "pending_spans": 0})
        self.assertIn("&lt;translated&gt;", page)
        self.assertNotIn("<translated>", page)

    def test_rejects_invalid_original_offsets(self):
        row = {"text": "old text", "translated_text": "new text", "passage_id": "id",
               "translation_segments": [{"start": 0, "end": 3, "original": "bad",
                                         "translation": "new"}]}
        with self.assertRaisesRegex(ValueError, "Invalid previous span"):
            select_phrases(row)

    def test_checkpoint_can_resume_and_rejects_different_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "progress.sqlite3"
            connection, cached = open_checkpoint(path, {"input": "first"})
            self.assertEqual(cached, {})
            with connection:
                connection.execute(
                    "INSERT INTO results VALUES (?, ?, ?)",
                    ("in the old book", "translated_unreviewed", "translated"),
                )
            connection.close()
            connection, cached = open_checkpoint(path, {"input": "first"})
            self.assertEqual(cached["in the old book"]["translation"], "translated")
            connection.close()
            with self.assertRaisesRegex(ValueError, "does not match"):
                open_checkpoint(path, {"input": "different"})


if __name__ == "__main__":
    unittest.main()
