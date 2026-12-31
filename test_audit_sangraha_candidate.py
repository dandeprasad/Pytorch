import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from audit_sangraha_candidate import audit
from prepare_indiccorpv2_candidate import sha256_file


class AuditSangrahaTests(unittest.TestCase):
    def test_audit_flags_sources_without_copying_text(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            source.mkdir()
            shard = source / "one.parquet"
            pq.write_table(pa.Table.from_pylist([
                {"doc_id": "a", "text": "తెలుగు", "source_file": "raw", "source_row": 0},
                {"doc_id": "b", "text": "english", "source_file": "raw", "source_row": 1},
            ]), shard)
            conflicts = source / "conflicts.jsonl"
            conflicts.write_text('{"source_file":"raw","source_row":0}\n', encoding="utf-8")
            manifest = {
                "source_id": "ai4bharat-sangraha-synthetic-telugu", "training_ready": False,
                "conflict_report": {"file": conflicts.name, "sha256": sha256_file(conflicts)},
                "files": [{"output_file": shard.name, "output_sha256": sha256_file(shard), "output_rows": 2}],
                "counts": {"kept_rows": 2, "rows_without_telugu_block": 1,
                           "rows_with_replacement_character": 0, "rows_with_control_character": 0},
            }
            (source / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            output = root / "audit"
            result = audit(source, output)
            findings = [json.loads(line) for line in (output / "findings.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(findings), 2)
            self.assertIn("conflicting_source_id", findings[0]["flags"])
            self.assertIn("without_telugu_block", findings[1]["flags"])
            self.assertNotIn("english", (output / "findings.jsonl").read_text(encoding="utf-8"))
            self.assertFalse(result["training_ready"])
            with self.assertRaises(FileExistsError):
                audit(source, output)


if __name__ == "__main__":
    unittest.main()
