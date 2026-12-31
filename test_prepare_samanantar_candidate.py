import json
import tempfile
import unittest
from pathlib import Path

from prepare_samanantar_candidate import normalize_record, prepare


def pair(source="hello", target="తెలుగు"):
    return {
        "source": source, "target": target, "index": 1,
        "source_language": "en", "target_language": "te",
        "rights_id": "ai4bharat-samanantar-v1",
    }


class PrepareSamanantarTests(unittest.TestCase):
    def test_normalizes_and_flags_without_discarding_pair(self):
        result = normalize_record(pair("e\u0301", "abc\ufffd"), "shard-00000.jsonl", 2)
        self.assertEqual(result["source"], "\u00e9")
        self.assertEqual(result["target"], "abc\ufffd")
        self.assertEqual(result["quality_flags"], ["target_without_telugu_block", "replacement_character"])
        self.assertEqual(result["extracted_line"], 2)

    def test_preserves_every_pair_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "input"
            source.mkdir()
            shard = source / "shard-00000.jsonl"
            shard.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in [pair(), pair("", "abc")]) + "\n", encoding="utf-8")
            catalog = root / "catalog.json"
            catalog.write_text("{}", encoding="utf-8")
            output = root / "output"
            result = prepare(source, output, 1, 2, [], catalog)
            rows = [json.loads(line) for line in (output / shard.name).read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]["quality_flags"], ["empty_source", "target_without_telugu_block"])
            self.assertEqual(result["counts"]["records_with_flags"], 1)
            self.assertFalse(result["training_ready"])
            with self.assertRaises(FileExistsError):
                prepare(source, output, 1, 2, [], catalog)

    def test_rejects_bad_schema_and_missing_shards(self):
        with self.assertRaises(ValueError):
            normalize_record({"source": None}, "test", 1)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(ValueError, "shard set"):
                prepare(root, root / "out", 1, 0, [], root / "catalog.json")


if __name__ == "__main__":
    unittest.main()
