import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from prepare_sangraha_documents import SCHEMA, sha256_file
from remove_sangraha_unknown_markers import create_clean_copy, remove_markers


class RemoveUnknownMarkersTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pilot = self.root / "pilot"
        self.pilot.mkdir()
        self.output = self.root / "cleaned"
        self.data = self.pilot / "input.parquet"
        self.rows = [
            {"doc_id": "same", "text": "Text (<unk> <UNK>) and (<unk>value)\nend <unk>",
             "source_file": "raw.parquet", "source_row": 1},
            {"doc_id": "same", "text": "Another unchanged document with enough text.",
             "source_file": "raw.parquet", "source_row": 2},
        ]
        pq.write_table(pa.Table.from_pylist(self.rows, schema=SCHEMA), self.data)
        conflict = self.pilot / "id-conflicts.jsonl"
        conflict.write_text(
            "".join(json.dumps({
                "doc_id": row["doc_id"], "source_file": row["source_file"],
                "source_row": row["source_row"], "text_sha256": "old",
            }) + "\n" for row in self.rows), encoding="utf-8"
        )
        manifest = {
            "counts": {"kept_rows": 2},
            "files": [{"output_file": self.data.name, "output_sha256": sha256_file(self.data),
                       "output_rows": 2}],
            "conflict_report": {"file": conflict.name, "sha256": sha256_file(conflict)},
            "conflicting_ids": 1, "processing": [], "training_ready": False,
        }
        (self.pilot / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def test_removes_only_markers_and_marker_only_parentheses(self):
        text, markers, wrappers = remove_markers(self.rows[0]["text"])
        self.assertEqual(text, "Text  and (value)\nend ")
        self.assertEqual((markers, wrappers), (4, 1))

    def test_creates_copy_preserving_documents_and_provenance(self):
        original_digest = sha256_file(self.data)
        create_clean_copy(self.pilot, self.output)
        result = pq.read_table(self.output / self.data.name).to_pylist()
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["text"], "Text  and (value)\nend ")
        self.assertEqual(result[0]["source_file"], "raw.parquet")
        self.assertEqual(result[0]["source_row"], 1)
        self.assertEqual(result[1], self.rows[1])
        self.assertEqual(sha256_file(self.data), original_digest)
        manifest = json.loads((self.output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["unknown_marker_removal"]["markers_removed"], 4)
        self.assertFalse(manifest["training_ready"])
        self.assertEqual(manifest["files"][0]["output_sha256"], sha256_file(self.output / self.data.name))
        conflicts = (self.output / "id-conflicts.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(conflicts), 2)
        self.assertNotEqual(json.loads(conflicts[0])["text_sha256"], "old")

    def test_refuses_overwrite_and_empty_document(self):
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            create_clean_copy(self.pilot, self.output)
        self.output.rmdir()
        self.rows[0]["text"] = "(<unk>)"
        pq.write_table(pa.Table.from_pylist(self.rows, schema=SCHEMA), self.data)
        manifest_path = self.pilot / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["files"][0]["output_sha256"] = sha256_file(self.data)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "becomes empty"):
            create_clean_copy(self.pilot, self.output)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
