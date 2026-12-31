import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from audit_sangraha_grouping import audit
from prepare_indiccorpv2_candidate import sha256_file
from validate_sangraha_grouping import validate


class SangrahaGroupingTests(unittest.TestCase):
    def test_transitive_id_and_text_groups_across_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = []
            for index, rows in enumerate([
                [("id-a", "one"), ("id-a", "TWO")],
                [("id-b", " two "), ("id-c", "different")],
            ]):
                path = root / f"{index}.parquet"
                pq.write_table(pa.table({"doc_id": [r[0] for r in rows], "text": [r[1] for r in rows]}), path)
                files.append({"output_file": path.name, "output_rows": len(rows),
                              "output_sha256": sha256_file(path)})
            source = root / "manifest.json"
            source.write_text(json.dumps({"source_id": "ai4bharat-sangraha-synthetic-telugu",
                                         "training_ready": False, "counts": {"kept_rows": 4},
                                         "files": files}), encoding="utf-8")
            output = root / "groups"
            result = audit(source, output)
            self.assertEqual(result["counts"]["document_id_groups"], 1)
            self.assertEqual(result["counts"]["text_groups"], 1)
            self.assertEqual(result["counts"]["components"], 1)
            self.assertEqual(result["counts"]["records_in_components"], 3)
            component = json.loads((output / "components.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(component["records"], [
                {"shard": "0.parquet", "row": 1}, {"shard": "0.parquet", "row": 2},
                {"shard": "1.parquet", "row": 1},
            ])
            validation = validate(output)
            self.assertEqual(validation["counts"]["records_in_components"], 3)
            with self.assertRaises(FileExistsError):
                audit(source, output)

    def test_mismatched_hash_fails_without_final_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "0.parquet"
            pq.write_table(pa.table({"doc_id": ["id"], "text": ["value"]}), path)
            source = root / "manifest.json"
            source.write_text(json.dumps({"source_id": "ai4bharat-sangraha-synthetic-telugu",
                                         "training_ready": False, "counts": {"kept_rows": 1},
                                         "files": [{"output_file": path.name, "output_rows": 1,
                                                    "output_sha256": "0" * 64}]}), encoding="utf-8")
            output = root / "groups"
            with self.assertRaises(ValueError):
                audit(source, output)
            self.assertFalse(output.exists())

    def test_validation_rejects_missing_component_member(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "0.parquet"
            pq.write_table(pa.table({"doc_id": ["id", "id", "id"], "text": ["a", "b", "c"]}), path)
            source = root / "manifest.json"
            source.write_text(json.dumps({"source_id": "ai4bharat-sangraha-synthetic-telugu",
                                         "training_ready": False, "counts": {"kept_rows": 3},
                                         "files": [{"output_file": path.name, "output_rows": 3,
                                                    "output_sha256": sha256_file(path)}]}), encoding="utf-8")
            output = root / "groups"
            audit(source, output)
            component = output / "components.jsonl"
            row = json.loads(component.read_text(encoding="utf-8"))
            row["records"].pop()
            component.write_text(json.dumps(row) + "\n", encoding="utf-8")
            manifest = output / "manifest.json"
            report = json.loads(manifest.read_text(encoding="utf-8"))
            report["outputs"]["components.jsonl"]["sha256"] = sha256_file(component)
            manifest.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate(output)
            self.assertFalse((output / "validation.json").exists())


if __name__ == "__main__":
    unittest.main()
