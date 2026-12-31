import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from prepare_indiccorpv2_candidate import prepare, quality_flags, verify_raw


class PrepareIndicCorpTests(unittest.TestCase):
    def test_quality_flags_are_explicit_and_non_destructive(self):
        self.assertEqual(quality_flags("తెలుగు\n".encode()), [])
        self.assertEqual(quality_flags(b"\xff\n"), ["invalid_utf8"])
        self.assertEqual(quality_flags("x\ufffd\n".encode()), ["without_telugu_block", "replacement_character"])
        self.assertIn("not_nfc", quality_flags("తెలుగు e\u0301\n".encode()))

    def test_separates_flagged_rows_and_preserves_input(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "input"
            source.mkdir()
            shard = source / "shard-00000.txt"
            original = "తెలుగు\nabc\nతెలుగు \ufffd\n".encode()
            shard.write_bytes(original)
            catalog = root / "catalog.json"
            catalog.write_text("{}", encoding="utf-8")
            output = root / "output"
            manifest = prepare(source, output, 1, 3, {}, catalog)
            self.assertEqual(shard.read_bytes(), original)
            self.assertEqual((output / shard.name).read_bytes(), "తెలుగు\n".encode())
            review = [json.loads(line) for line in (output / "shard-00000.review.jsonl").read_text().splitlines()]
            self.assertEqual([x["source_line"] for x in review], [2, 3])
            self.assertEqual(manifest["counts"]["input_rows"], 3)
            self.assertEqual(manifest["counts"]["kept_rows"], 1)
            self.assertEqual(manifest["counts"]["review_rows"], 2)
            self.assertFalse(manifest["training_ready"])
            with self.assertRaises(FileExistsError):
                prepare(source, output, 1, 3, {}, catalog)

    def test_raw_checksum_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "source.txt"
            raw.write_bytes(b"source")
            checksum = root / "checksum.sha256"
            checksum.write_text(hashlib.sha256(b"other").hexdigest() + "  old-path\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                verify_raw(raw, checksum)


if __name__ == "__main__":
    unittest.main()
