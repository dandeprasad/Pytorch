import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from audit_ocr_readiness import fingerprint
from prepare_indiccorpv2_candidate import sha256_file
from propose_ocr_split_references import propose, validate


def save(path, value):
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def page(doc, digest, number, status="text"):
    return {"document_id": doc, "source_sha256": digest, "source_database": "ocr.sqlite",
            "page_number": number, "kind": "Ebooks", "recorded_status": status}


class OCRSplitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.index = root / "index"
        self.index.mkdir()
        self.output = root / "proposal"
        self.database = root / "ocr.sqlite"
        self.database.write_text("source", encoding="utf-8")
        audit = root / "audit.json"
        save(audit, {"database_fingerprints": [fingerprint(self.database)]})
        audit_validation = root / "audit-validation.json"
        save(audit_validation, {"status": "passed"})
        a, b = "a" * 64, "b" * 64
        files = {
            "working-pages.jsonl": [page("one", a, 1), page("two", a, 1), page("three", b, 1)],
            "held-pages.jsonl": [page("four", b, 2)],
            "excluded-empty-pages.jsonl": [page("one", a, 2, "empty")],
        }
        for name, rows in files.items():
            (self.index / name).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        counts = {"working_index": 3, "held_for_review": 1, "excluded_empty": 1, "recorded_pages": 5}
        manifest = self.index / "manifest.json"
        save(manifest, {"status": "review-only-page-index", "training_ready": False, "counts": counts,
                        "readiness_audit": str(audit), "readiness_audit_sha256": sha256_file(audit),
                        "readiness_validation": str(audit_validation),
                        "readiness_validation_sha256": sha256_file(audit_validation),
                        "outputs": {name: {"sha256": sha256_file(self.index / name)} for name in files}})
        save(self.index / "validation.json", {"status": "passed", "training_ready": False,
                                               "manifest_sha256": sha256_file(manifest), "counts": counts})

    def test_checksum_groups_and_held_pages_stay_together(self):
        report = propose(self.index, self.output)
        codes = pq.read_table(self.output / report["assignment_file"]).column("assignment").to_pylist()
        self.assertEqual(codes[0], codes[1])
        self.assertEqual(codes[2], 3)
        self.assertEqual(report["grouping"]["working_pages_held_by_group"], 1)
        result = validate(self.index, self.output)
        self.assertEqual((result["held_pages"], result["excluded_empty_pages"]), (1, 1))

    def test_changed_assignment_rejected_even_with_updated_checksum(self):
        report = propose(self.index, self.output)
        path = self.output / report["assignment_file"]
        pq.write_table(pa.table({"assignment": pa.array([0, 1, 3], type=pa.uint8())}), path)
        report["assignment_sha256"] = sha256_file(path)
        save(self.output / "manifest.json", report)
        with self.assertRaises(ValueError):
            validate(self.index, self.output)
        self.assertFalse((self.output / "validation.json").exists())

    def test_changed_database_rejected(self):
        self.database.write_text("changed source", encoding="utf-8")
        with self.assertRaises(ValueError):
            propose(self.index, self.output)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
