import tempfile
import unittest
from pathlib import Path

from sample_clean_candidate_references import chunk, sample_chunks


class SampleChunkTests(unittest.TestCase):
    def test_samples_cover_chunk_boundaries_and_empty_chunks(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = [Path(temp) / name for name in ("one", "empty", "two")]
            for path in paths:
                path.touch()
            chunks = [chunk(paths[0], "a", 2, "text"), chunk(paths[1], "b", 0, "text"),
                      chunk(paths[2], "c", 1, "text")]
            sample = sample_chunks(chunks, 100, "seed")
            self.assertEqual([(x["file"], x["record_number"]) for x in sample],
                             [(str(paths[0]), 1), (str(paths[0]), 2), (str(paths[2]), 1)])

    def test_missing_source_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):
                sample_chunks([chunk(Path(temp) / "missing", "x", 1, "text")], 1, "seed")


if __name__ == "__main__":
    unittest.main()
