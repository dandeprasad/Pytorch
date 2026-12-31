import unittest
from types import SimpleNamespace

from translate_history_mixed_pilot import review_html, translate_rows


class Tokenizer:
    def encode(self, text, out_type):
        return [text]

    def decode(self, tokens):
        return tokens[0]


class Translator:
    def __init__(self):
        self.calls = []

    def translate_batch(self, tokens, **kwargs):
        self.calls.extend(tokens)
        return [SimpleNamespace(hypotheses=[["<translated>"]]) for _ in tokens]


class TranslateMixedPilotTest(unittest.TestCase):
    def test_translates_all_spans_with_offsets_and_preserves_unmatched_text(self):
        sentence = "The tenses take the terminations of the nominative cases of the personal pronouns."
        row = {
            "script": "mixed", "text": "తెలుగు " + sentence + " తెలుగు " + sentence,
            "passage_id": "id", "source_key": "book", "pdf_page_first": 2,
            "pdf_page_last": 3, "source_file": "raw", "source_row": 4,
        }
        untouched = {**row, "passage_id": "other", "text": "తెలుగు మాత్రమే"}
        translator = Translator()
        results, unique_count = translate_rows([row, untouched], Tokenizer(), translator)
        self.assertEqual(unique_count, 1)
        self.assertEqual(len(translator.calls), 1)
        self.assertEqual(results[0]["text"], row["text"])
        self.assertEqual(results[0]["translated_text"], "తెలుగు <translated> తెలుగు <translated>")
        for segment in results[0]["translation_segments"]:
            self.assertEqual(row["text"][segment["start"]:segment["end"]], sentence)
        self.assertEqual(results[1]["translated_text"], untouched["text"])
        self.assertEqual(results[1]["translation_segments"], [])
        report = review_html(results, 2)
        self.assertIn("&lt;translated&gt;", report)
        self.assertNotIn("<translated>", report)
        self.assertIn("zero-based row: 4", report)

    def test_rejects_unexpected_result_count(self):
        class BadTranslator:
            def translate_batch(self, tokens, **kwargs):
                return []
        row = {"script": "mixed", "text": "The tenses take the terminations of the nominative cases of the personal pronouns."}
        with self.assertRaisesRegex(RuntimeError, "result count"):
            translate_rows([row], Tokenizer(), BadTranslator())

    def test_empty_or_truncated_results_remain_unchanged_and_pending(self):
        class IncompleteTranslator:
            def translate_batch(self, tokens, **kwargs):
                return [SimpleNamespace(hypotheses=[["token"] * 512])]
        text = "The tenses take the terminations of the nominative cases of the personal pronouns."
        rows, _ = translate_rows(
            [{"script": "mixed", "text": text}], Tokenizer(), IncompleteTranslator()
        )
        self.assertEqual(rows[0]["translated_text"], text)
        self.assertEqual(rows[0]["translation_segments"][0]["status"], "pending_truncated_output")
        self.assertIsNone(rows[0]["translation_segments"][0]["translation"])


if __name__ == "__main__":
    unittest.main()
