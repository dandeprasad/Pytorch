import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import ocr_collection_tracker as job
import run_andhra_parallel_ocr as parallel


class ParallelAndhraTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source.sqlite"
        with closing(job.connect(self.source)) as db, db:
            for number in range(9):
                db.execute(
                    "INSERT INTO sources VALUES (?,?,?,?,?,?,?)",
                    (f"file-{number}.pdf", f"sha-{number}", None, "pending", None, "[]", job.now()),
                )
            db.execute(
                "INSERT INTO sources VALUES (?,?,?,?,?,?,?)",
                ("stalled.pdf", "stalled-sha", 200, "running", None, "[]", job.now()),
            )
            db.commit()
        self.config = {"language": "tel+eng"}

    def test_split_is_disjoint_and_defers_running_source(self):
        with patch.object(parallel, "SOURCE_DB", self.source):
            ledger = parallel.create_ledger(self.config)
        sources = [row["path"] for batch in ledger["batches"] for row in batch["sources"]]
        self.assertEqual(len(sources), 9)
        self.assertEqual(len(set(sources)), 9)
        self.assertNotIn("stalled.pdf", sources)
        self.assertEqual(ledger["deferred_original_sources"][0]["path"], "stalled.pdf")
        self.assertEqual([len(batch["sources"]) for batch in ledger["batches"]], [3, 2, 2, 2])

    def test_batch_resume_validates_membership_and_provenance(self):
        batch = {"id": 1, "sources": [
            {"path": "a.pdf", "sha256": "a-sha", "source_urls": "[]"},
            {"path": "b.pdf", "sha256": "b-sha", "source_urls": "[]"},
        ]}
        path = self.root / "batch.sqlite"
        parallel.prepare_batch(path, batch, self.config)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("UPDATE sources SET status='complete' WHERE path='a.pdf'")
        parallel.prepare_batch(path, batch, self.config)
        with closing(sqlite3.connect(path)) as db, db:
            self.assertEqual(db.execute("SELECT status FROM sources WHERE path='a.pdf'").fetchone()[0], "complete")
            db.execute("UPDATE sources SET sha256='wrong' WHERE path='b.pdf'")
        with self.assertRaisesRegex(ValueError, "membership differs"):
            parallel.prepare_batch(path, batch, self.config)


if __name__ == "__main__":
    unittest.main()
