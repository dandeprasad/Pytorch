import gzip
import json
import tempfile
import unittest
from pathlib import Path

from prepare_dakshina_train_candidate import prepare, record_line, sha256_file


class PrepareDakshinaTests(unittest.TestCase):
    def test_records_preserve_columns_and_flag_bad_text(self):
        record = record_line("transliteration_lexicon", "తెలుగు\ttelugu\t2\n", 4)
        self.assertEqual(record["fields"], ["తెలుగు", "telugu", "2"])
        self.assertEqual(record["source_line"], 4)
        self.assertEqual(record["quality_flags"], [])
        self.assertIn("without_telugu_block", record_line("native_wikipedia", "abc\n", 1)["quality_flags"])
        with self.assertRaises(ValueError):
            record_line("transliteration_lexicon", "too\tfew\n", 1)

    def test_candidates_preserve_lines_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "train.gz"
            with gzip.open(source, "wt", encoding="utf-8") as f:
                f.write("తెలుగు\nabc\n")
            catalog = root / "catalog.json"
            catalog.write_text("{}", encoding="utf-8")
            inputs = {"native_wikipedia": {"path": str(source), "sha256": sha256_file(source)}}
            output = root / "output"
            result = prepare(inputs, output, catalog)
            rows = [json.loads(line) for line in (output / "native_wikipedia.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(result["datasets"]["native_wikipedia"]["counts"]["records_with_flags"], 1)
            self.assertEqual(result["split"], "train")
            self.assertFalse(result["training_ready"])
            with self.assertRaises(FileExistsError):
                prepare(inputs, output, catalog)


if __name__ == "__main__":
    unittest.main()
