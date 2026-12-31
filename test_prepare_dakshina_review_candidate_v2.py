import json
import tempfile
import unittest
from pathlib import Path

from prepare_dakshina_review_candidate_v2 import prepare
from prepare_indiccorpv2_candidate import sha256_file
from validate_dakshina_review_candidate_v2 import validate


class PrepareDakshinaReviewTests(unittest.TestCase):
    def test_holds_overlap_and_privacy_without_losing_source_positions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_dir, audit_dir = root / "v1", root / "audit"
            source_dir.mkdir()
            audit_dir.mkdir()
            datasets, candidates = {}, {}
            for kind, size in (("native_wikipedia", 3), ("transliteration_lexicon", 1)):
                path = source_dir / f"{kind}.jsonl"
                path.write_text("".join(json.dumps({"source_line": n, "text": "content"}) + "\n"
                                        for n in range(1, size + 1)), encoding="utf-8")
                datasets[kind] = {"output": path.name, "output_sha256": sha256_file(path),
                                  "counts": {"records": size}}
                candidates[kind] = {"candidate_file": str(path), "sha256": sha256_file(path),
                                    "counts": {"overlap_records": int(kind == "native_wikipedia"),
                                               "privacy_records": int(kind == "native_wikipedia")}}
            source = source_dir / "manifest.json"
            source.write_text(json.dumps({"source_id": "google-dakshina", "split": "train",
                "training_ready": False, "license": "CC-BY-SA-4.0", "datasets": datasets}), encoding="utf-8")
            outputs = {}
            for name, number in (("overlap", 1), ("privacy", 2)):
                path = audit_dir / f"{name}.jsonl"
                path.write_text(json.dumps({"candidate": "native_wikipedia", "candidate_line": number}) + "\n",
                                encoding="utf-8")
                outputs[name] = {"file": path.name, "sha256": sha256_file(path)}
            audit = audit_dir / "manifest.json"
            checksums = audit_dir / "checksums.txt"
            checksums.write_text("test", encoding="utf-8")
            audit.write_text(json.dumps({"status": "review-only", "training_ready": False,
                "candidate_manifest_sha256": sha256_file(source), "heldout": {},
                "checksum_file": str(checksums), "checksum_sha256": sha256_file(checksums),
                "candidates": candidates, "outputs": outputs}), encoding="utf-8")
            output = root / "v2"
            result = prepare(source, audit, output)
            self.assertEqual(result["datasets"]["native_wikipedia"]["counts"]["candidate_records"], 1)
            self.assertEqual(result["review"]["records"], 2)
            rows = [json.loads(line) for line in (output / "native_wikipedia.jsonl").read_text().splitlines()]
            self.assertEqual([row["source_line"] for row in rows], [3])
            self.assertNotIn("content", (output / "review.jsonl").read_text())
            validation = validate(output, output / "validation.json")
            self.assertEqual(validation["status"], "passed")
            with self.assertRaises(FileExistsError):
                prepare(source, audit, output)


if __name__ == "__main__":
    unittest.main()
