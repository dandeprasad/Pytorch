"""Materialize separately selectable testing data from validated split references."""

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from prepare_indiccorpv2_candidate import sha256_file, write_json


ROOT = Path(r"E:\TeluguLLM")
OUTPUT = ROOT / "04_splits" / "testing-only" / "other-sources-2026-12-31"
SPLIT_CODES = {"proposed_train": 0, "proposed_validation": 1, "proposed_test": 2, "held_for_review": 3}
SOURCE_CODES = {"proposed_source_train": 0, "held_for_review": 3}


def verify_evidence(evidence):
    for info in evidence.values():
        if sha256_file(Path(info["path"])) != info["sha256"]:
            raise ValueError(f"Evidence changed: {info['path']}")


def load_specs(root):
    evidence, datasets = {}, {}

    def track(key, path, digest=None):
        actual = sha256_file(path)
        if digest is not None and actual != digest:
            raise ValueError(f"Evidence checksum mismatch: {path}")
        evidence[key] = {"path": str(path), "sha256": actual}
        return json.loads(path.read_text(encoding="utf-8"))

    def proposal(key, directory, status, codes):
        path = directory / "manifest.json"
        report = track(key + "_proposal", path)
        valid = track(key + "_validation", directory / "validation.json")
        if (report["training_ready"] is not False or report["codes"] != codes
                or valid["status"] != status or valid["training_ready"] is not False
                or valid["proposal_manifest_sha256"] != evidence[key + "_proposal"]["sha256"]):
            raise ValueError(f"Incompatible proposal validation: {key}")
        return report

    def add(key, license_label, entries, expected_train):
        if key in datasets or not entries or type(expected_train) is not int or expected_train < 0:
            raise ValueError(f"Invalid dataset specification: {key}")
        if len({Path(item["source"]).name for item in entries}) != len(entries):
            raise ValueError(f"Duplicate output filenames: {key}")
        datasets[key] = {"license": license_label, "entries": entries, "expected_train": expected_train}

    def entry(source, source_sha, rows, assignment, assignment_sha):
        if (source.suffix not in (".jsonl", ".parquet") or type(rows) is not int or rows < 0
                or Path(assignment.name).name != assignment.name):
            raise ValueError("Invalid source or assignment metadata")
        return {"source": str(source), "source_sha256": source_sha, "rows": rows,
                "assignment": str(assignment), "assignment_sha256": assignment_sha}

    paths = {
        "sangraha": root / "manifests" / "sangraha-proposed-splits-2026-12-31",
        "samanantar": root / "04_splits" / "review-only" / "samanantar-proposal-2026-12-31",
        "dakshina": root / "04_splits" / "review-only" / "dakshina-source-boundaries-2026-12-31",
        "songs": root / "04_splits" / "review-only" / "song-proposal-2026-12-31",
        "ebooks": root / "04_splits" / "review-only" / "ebook-proposal-2026-12-31",
    }
    for name in ("sangraha", "samanantar"):
        report = proposal(name, paths[name], "verified-provisional-assignments-only", SPLIT_CODES)
        candidate_path = Path(report["candidate_manifest"])
        candidate = track(name + "_candidate", candidate_path, report["candidate_manifest_sha256"])
        expected_id = {"sangraha": "ai4bharat-sangraha-synthetic-telugu",
                       "samanantar": "ai4bharat-samanantar"}[name]
        if candidate["source_id"] != expected_id or candidate["training_ready"] is not False:
            raise ValueError(f"Unexpected candidate: {name}")
        for label, info in report["inputs" if name == "sangraha" else "evidence"].items():
            path = Path(info["path"])
            if sha256_file(path) != info["sha256"]:
                raise ValueError(f"Proposal evidence changed: {path}")
            evidence[name + "_" + label] = info
        inputs = []
        for item in report["outputs"]:
            if Path(item["candidate_shard"]).name != item["candidate_shard"] or Path(item["file"]).name != item["file"]:
                raise ValueError("Invalid split shard path")
            inputs.append(entry(candidate_path.parent / item["candidate_shard"], item["candidate_sha256"],
                                item["rows"], paths[name] / item["file"], item["sha256"]))
        license_label = candidate["dataset_license" if name == "sangraha" else "license"]
        add(name, license_label, inputs, report["counts"]["proposed_train"])

    report = proposal("dakshina", paths["dakshina"], "verified-source-boundary-references-only", SOURCE_CODES)
    candidate_path = Path(report["candidate_manifest"])
    candidate = track("dakshina_candidate", candidate_path, report["candidate_manifest_sha256"])
    if candidate["source_id"] != "google-dakshina" or candidate["training_ready"] is not False:
        raise ValueError("Unexpected Dakshina candidate")
    for label, info in report["evidence"].items():
        if sha256_file(Path(info["path"])) != info["sha256"]:
            raise ValueError("Dakshina evidence changed")
        evidence["dakshina_" + label] = info
    for label, info in report["selected_heldout_source_files"].items():
        if sha256_file(Path(info["path"])) != info["sha256"]:
            raise ValueError("Dakshina held-out source changed")
        evidence["dakshina_heldout_" + label] = {"path": info["path"], "sha256": info["sha256"]}
    for kind in ("native_wikipedia", "transliteration_lexicon"):
        item = report["datasets"][kind]
        if Path(item["assignments"]).name != item["assignments"]:
            raise ValueError("Invalid Dakshina assignment path")
        inputs = [entry(Path(item["candidate"]), item["candidate_sha256"], item["rows"],
                        paths["dakshina"] / item["assignments"], item["assignments_sha256"])]
        add("dakshina-" + kind, report["license"], inputs, item["proposed_source_train"])

    report = proposal("songs", paths["songs"], "verified-provisional-assignments-only", SPLIT_CODES)
    for label, info in report["evidence"].items():
        if sha256_file(Path(info["path"])) != info["sha256"]:
            raise ValueError("Song evidence changed")
        evidence["songs_" + label] = info
    if report["outputs"]["annamayya_review.jsonl"]["counts"]["proposed_train"] != 0:
        raise ValueError("Unexpected Annamayya review assignment")
    item = report["outputs"]["annamayya_songs.jsonl"]
    path = paths["songs"] / item["file"]
    add("annamayya", report["license"],
        [entry(Path(item["input"]["path"]), item["input"]["sha256"], sum(item["counts"].values()),
               path, item["sha256"])], item["counts"]["proposed_train"])

    report = proposal("ebooks", paths["ebooks"], "verified-provisional-assignments-only", SPLIT_CODES)
    for name in ("gutenberg", "wikisource", "internet-archive"):
        book = report["sources"][name]
        for label, info in book["evidence"].items():
            if sha256_file(Path(info["path"])) != info["sha256"]:
                raise ValueError(f"Ebook evidence changed: {name}")
            evidence["ebooks_" + name + "_" + label] = info
        if sum(book["counts"].values()) < book["outputs"]["passages.jsonl"]["rows"]:
            raise ValueError("Inconsistent ebook counts")
        item = book["outputs"]["passages.jsonl"]
        add(name + "-ebooks", "Per-item rights and attribution require review",
            [entry(Path(item["input"]["path"]), item["input"]["sha256"], item["rows"],
                   paths["ebooks"] / item["file"], item["sha256"])], book["counts"]["proposed_train"])
    return evidence, datasets


def assignment_values(item):
    path = Path(item["assignment"])
    if sha256_file(path) != item["assignment_sha256"]:
        raise ValueError(f"Assignment changed: {path}")
    table = pq.read_table(path)
    if table.column_names != ["assignment"]:
        raise ValueError("Unexpected assignment columns")
    values = table.column("assignment").to_pylist()
    if (len(values) != item["rows"] or any(type(value) is not int or value not in (0, 1, 2, 3) for value in values)
            or sha256_file(path) != item["assignment_sha256"]):
        raise ValueError(f"Assignment rows invalid: {path}")
    return values


def filter_jsonl(source, output, values):
    selected = 0
    with source.open("rb") as reader, output.open("xb") as writer:
        count = 0
        for count, line in enumerate(reader, 1):
            if count > len(values):
                raise ValueError("Extra source rows")
            if values[count - 1] == 0:
                writer.write(line)
                selected += 1
        if count != len(values):
            raise ValueError("Source row count mismatch")
    return selected


def verify_jsonl(source, output, values):
    selected = 0
    with source.open("rb") as reader, output.open("rb") as train:
        count = 0
        for count, line in enumerate(reader, 1):
            if count > len(values):
                raise ValueError("Extra source rows")
            if values[count - 1] == 0:
                if train.readline() != line:
                    raise ValueError("Filtered JSONL content mismatch")
                selected += 1
        if count != len(values) or train.read(1):
            raise ValueError("Filtered JSONL row count mismatch")
    return selected


def filter_parquet(source, output, values):
    table = pq.read_table(source)
    if table.num_rows != len(values):
        raise ValueError("Parquet source row count mismatch")
    selected = table.filter(pa.array([value == 0 for value in values], type=pa.bool_()))
    pq.write_table(selected, output, compression="zstd")
    return selected.num_rows


def verify_parquet(source, output, values):
    table = pq.read_table(source)
    if table.num_rows != len(values):
        raise ValueError("Parquet source row count mismatch")
    expected = table.filter(pa.array([value == 0 for value in values], type=pa.bool_()))
    actual = pq.read_table(output)
    if not actual.equals(expected, check_metadata=True):
        raise ValueError("Filtered Parquet content mismatch")
    return actual.num_rows


def materialize(root, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    evidence, datasets = load_specs(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as temp:
        stage = Path(temp)
        results = {}
        for name, spec in datasets.items():
            directory = stage / name
            directory.mkdir()
            files, total = [], 0
            for item in spec["entries"]:
                source = Path(item["source"])
                if sha256_file(source) != item["source_sha256"]:
                    raise ValueError(f"Source changed: {source}")
                values = assignment_values(item)
                target = directory / source.name
                count = (filter_jsonl if source.suffix == ".jsonl" else filter_parquet)(source, target, values)
                if sha256_file(source) != item["source_sha256"] or sha256_file(Path(item["assignment"])) != item["assignment_sha256"]:
                    raise ValueError("Source or assignment changed during filtering")
                files.append({"input": item, "file": str(Path(name) / source.name),
                              "sha256": sha256_file(target), "train_rows": count})
                total += count
            if total != spec["expected_train"]:
                raise ValueError(f"Proposed train count mismatch: {name}")
            results[name] = {"license": spec["license"], "train_rows": total, "files": files}
            print(f"Prepared {name}: {total:,} rows", flush=True)
        verify_evidence(evidence)
        report = {
            "status": "testing-only-train-data", "training_ready": False, "testing_use_only": True,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "evidence": evidence, "datasets": results,
            "method": "Materialize only code 0 from each validated source-specific assignment; preserve original complete rows and ordering.",
            "limitations": [
                "Isolated local testing only, not a fully reviewed or production training release. No training was run.",
                "Validation, test and held rows remain excluded and are referenced by the original proposal manifests.",
                "Do not combine datasets without resolving cross-source duplicates, shared works and evaluation leakage.",
                "Privacy, near-duplicate, source and edition rights, and attribution checks remain incomplete.",
                "Samanantar is CC BY-NC; Dakshina native and lexicon data remain separate. Structured pairs and metadata are not flattened.",
                "Wikisource song records, OCR page indexes and other sources without an eligible clean candidate are not included.",
            ],
        }
        write_json(stage / "manifest.json", report)
        stage.rename(output)
    return report


def validate(root, output):
    destination = output / "validation.json"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite: {destination}")
    path = output / "manifest.json"
    digest = sha256_file(path)
    report = json.loads(path.read_text(encoding="utf-8"))
    evidence, datasets = load_specs(root)
    if (report["status"] != "testing-only-train-data" or report["training_ready"] is not False
            or report["testing_use_only"] is not True or report["evidence"] != evidence
            or set(report["datasets"]) != set(datasets)):
        raise ValueError("Testing dataset evidence mismatch")
    counts = {}
    for name, spec in datasets.items():
        result = report["datasets"][name]
        if result["license"] != spec["license"] or len(result["files"]) != len(spec["entries"]):
            raise ValueError("Testing dataset metadata mismatch")
        total = 0
        for item, file in zip(spec["entries"], result["files"]):
            source = Path(item["source"])
            relative = str(Path(name) / source.name)
            if file["input"] != item or file["file"] != relative:
                raise ValueError("Testing shard provenance mismatch")
            target = output / relative
            if sha256_file(source) != item["source_sha256"] or sha256_file(target) != file["sha256"]:
                raise ValueError("Testing shard checksum mismatch")
            values = assignment_values(item)
            count = (verify_jsonl if source.suffix == ".jsonl" else verify_parquet)(source, target, values)
            if (count != file["train_rows"] or sha256_file(source) != item["source_sha256"]
                    or sha256_file(target) != file["sha256"]):
                raise ValueError("Testing shard content or stability mismatch")
            total += count
        if total != result["train_rows"] or total != spec["expected_train"]:
            raise ValueError("Testing dataset count mismatch")
        counts[name] = total
        print(f"Validated {name}: {total:,} rows", flush=True)
    verify_evidence(evidence)
    if sha256_file(path) != digest:
        raise ValueError("Testing dataset manifest changed")
    result = {
        "status": "verified-testing-only-train-data", "training_ready": False, "testing_use_only": True,
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "manifest_sha256": digest, "counts": counts,
        "limitations": ["Verifies filtering and source row integrity, not comprehensive rights, privacy or cross-source leakage."],
    }
    write_json(destination, result)
    return result


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2 or sys.argv[1] not in ("prepare", "validate"):
        raise SystemExit("Usage: python prepare_other_testing_sources.py <prepare|validate>")
    function = materialize if sys.argv[1] == "prepare" else validate
    result = function(ROOT, OUTPUT)
    print(json.dumps({name: item["train_rows"] for name, item in result["datasets"].items()}
                     if sys.argv[1] == "prepare" else result["counts"]))
