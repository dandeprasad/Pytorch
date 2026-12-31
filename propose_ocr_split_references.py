"""Create and validate review-only OCR page-reference assignments."""

import json
import re
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from audit_ocr_readiness import fingerprint
from prepare_indiccorpv2_candidate import sha256_file, write_json


ROOT = Path(r"E:\TeluguLLM")
INDEX = ROOT / "manifests" / "ocr-working-page-index-2026-12-31"
OUTPUT = ROOT / "04_splits" / "review-only" / "ocr-proposal-2026-12-31"
FILES = {
    "working-pages.jsonl": "working_index",
    "held-pages.jsonl": "held_for_review",
    "excluded-empty-pages.jsonl": "excluded_empty",
}
CODES = {"proposed_train": 0, "proposed_validation": 1, "proposed_test": 2, "held_for_review": 3}


def read_evidence(index):
    manifest_path = index / "manifest.json"
    manifest_hash = sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validation_path = index / "validation.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if (manifest["status"] != "review-only-page-index" or manifest["training_ready"] is not False
            or validation["status"] != "passed" or validation["training_ready"] is not False
            or validation["manifest_sha256"] != manifest_hash or validation["counts"] != manifest["counts"]):
        raise ValueError("OCR index validation mismatch")
    evidence = {
        "index_manifest": {"path": str(manifest_path), "sha256": manifest_hash},
        "index_validation": {"path": str(validation_path), "sha256": sha256_file(validation_path)},
    }
    for field in ("readiness_audit", "readiness_validation"):
        path = Path(manifest[field])
        digest = manifest[field + "_sha256"]
        if sha256_file(path) != digest:
            raise ValueError(f"OCR evidence changed: {path}")
        evidence[field] = {"path": str(path), "sha256": digest}
    audit = json.loads(Path(manifest["readiness_audit"]).read_text(encoding="utf-8"))
    fingerprints = audit["database_fingerprints"]
    if not fingerprints or any(not item or "path" not in item[0] for item in fingerprints):
        raise ValueError("Missing OCR database fingerprints")
    verify_fingerprints(fingerprints)
    for filename in FILES:
        path = index / filename
        digest = manifest["outputs"][filename]["sha256"]
        if sha256_file(path) != digest:
            raise ValueError(f"OCR page index changed: {path}")
        evidence[filename] = {"path": str(path), "sha256": digest}
    return manifest, evidence, fingerprints


def verify_fingerprints(fingerprints):
    if [fingerprint(Path(item[0]["path"])) for item in fingerprints] != fingerprints:
        raise ValueError("OCR database or WAL fingerprint changed")


def verify_evidence(evidence, fingerprints):
    for info in evidence.values():
        if sha256_file(Path(info["path"])) != info["sha256"]:
            raise ValueError(f"OCR evidence changed: {info['path']}")
    verify_fingerprints(fingerprints)


def load_pages(index, manifest):
    documents, keys = {}, set()
    groups, held_groups, working = Counter(), set(), []
    document_groups = defaultdict(set)
    counts = {}
    for filename, count_name in FILES.items():
        count = 0
        with (index / filename).open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                doc, digest = row["document_id"], row["source_sha256"]
                database, page, kind = row["source_database"], row["page_number"], row["kind"]
                if (not isinstance(doc, str) or not doc or not isinstance(digest, str)
                        or not re.fullmatch(r"[a-f0-9]{64}", digest)
                        or not isinstance(database, str) or not database
                        or type(page) is not int or page < 1 or not isinstance(kind, str) or not kind):
                    raise ValueError("Invalid OCR page identity")
                if doc in documents and documents[doc] != (digest, kind):
                    raise ValueError("Inconsistent OCR document identity")
                documents[doc] = (digest, kind)
                document_groups[digest].add(doc)
                key = (doc, database, page)
                if key in keys:
                    raise ValueError("Duplicate OCR page reference")
                keys.add(key)
                status = row["recorded_status"]
                if filename == "excluded-empty-pages.jsonl":
                    if status not in ("empty", "ocr_empty"):
                        raise ValueError("Excluded page lacks recorded empty status")
                elif filename == "held-pages.jsonl":
                    held_groups.add(digest)
                else:
                    if status in ("empty", "ocr_empty"):
                        raise ValueError("Empty page in working index")
                    working.append(digest)
                    groups[digest] += 1
                count += 1
        if count != manifest["counts"][count_name]:
            raise ValueError(f"OCR page count mismatch: {filename}")
        counts[count_name] = count
    if sum(counts.values()) != manifest["counts"]["recorded_pages"]:
        raise ValueError("OCR total page count mismatch")
    return working, groups, held_groups, documents, document_groups


def assign_groups(groups, held_groups):
    eligible = {group: size for group, size in groups.items() if group not in held_groups}
    total = sum(eligible.values())
    if not total:
        raise ValueError("No eligible OCR page references")
    targets = (total * 0.9, total * 0.05, total * 0.05)
    counts = [0, 0, 0]
    assigned = {group: CODES["held_for_review"] for group in held_groups}
    for group, size in sorted(eligible.items(), key=lambda entry: (-entry[1], entry[0])):
        code = min(range(3), key=lambda candidate: (
            sum((counts[i] + (size if i == candidate else 0) - targets[i]) ** 2 for i in range(3)),
            candidate,
        ))
        counts[code] += size
        assigned[group] = code
    return assigned


def expected_assignments(index, manifest):
    working, groups, held, documents, document_groups = load_pages(index, manifest)
    assigned = assign_groups(groups, held)
    codes = bytearray(assigned[digest] for digest in working)
    return codes, {
        "documents_with_indexed_pages": len(documents),
        "recorded_source_checksum_groups": len(document_groups),
        "checksum_groups_with_multiple_documents": sum(len(docs) > 1 for docs in document_groups.values()),
        "documents_in_multi_document_checksum_groups": sum(len(docs) for docs in document_groups.values() if len(docs) > 1),
        "checksum_groups_with_held_pages": len(held),
        "working_pages_held_by_group": codes.count(CODES["held_for_review"]),
    }


def count_codes(codes):
    return {name: codes.count(code) for name, code in CODES.items()}


def propose(index, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    manifest, evidence, fingerprints = read_evidence(index)
    codes, grouping = expected_assignments(index, manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as temp:
        stage = Path(temp)
        name = "working-pages.assignments.parquet"
        pq.write_table(pa.table({"assignment": pa.array(codes, type=pa.uint8())}), stage / name, compression="zstd")
        verify_evidence(evidence, fingerprints)
        report = {
            "status": "proposed-reference-assignments-only", "training_ready": False,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "evidence": evidence, "codes": CODES, "counts": count_codes(codes), "grouping": grouping,
            "assignment_file": name, "assignment_sha256": sha256_file(stage / name),
            "reference_format": "Each assignment row corresponds to the same one-based JSONL row in working-pages.jsonl.",
            "held_pages": {"path": evidence["held-pages.jsonl"]["path"], "count": manifest["counts"]["held_for_review"]},
            "excluded_empty_pages": {"path": evidence["excluded-empty-pages.jsonl"]["path"], "count": manifest["counts"]["excluded_empty"]},
            "method": "Group documents by recorded source SHA-256; hold groups containing held pages. Assign eligible groups in descending page-count order, checksum as tie-breaker, minimizing squared deviation from 90/5/5 page targets.",
            "limitations": [
                "Provisional page references only, not text or an approved training release.",
                "Recorded source checksums are not newly computed from source PDFs. Different editions and related works can have different checksums.",
                "OCR text quality, document rights, privacy, cross-source leakage and near-duplicates remain unresolved.",
                "Recorded empty status is not proof of a visually blank page. Excluded and held pages remain in the original indexes and databases.",
                "Database size and modification time checks do not provide an atomic multi-database snapshot.",
            ],
        }
        write_json(stage / "manifest.json", report)
        stage.rename(output)
    return report


def validate(index, output):
    destination = output / "validation.json"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite: {destination}")
    path = output / "manifest.json"
    digest = sha256_file(path)
    report = json.loads(path.read_text(encoding="utf-8"))
    manifest, evidence, fingerprints = read_evidence(index)
    if (report["status"] != "proposed-reference-assignments-only" or report["training_ready"] is not False
            or report["evidence"] != evidence or report["codes"] != CODES):
        raise ValueError("OCR proposal evidence mismatch")
    expected, grouping = expected_assignments(index, manifest)
    name = report["assignment_file"]
    if Path(name).name != name or sha256_file(output / name) != report["assignment_sha256"]:
        raise ValueError("OCR assignment checksum mismatch")
    observed = pq.read_table(output / name, columns=["assignment"]).column("assignment").to_pylist()
    if (observed != list(expected) or report["counts"] != count_codes(expected) or report["grouping"] != grouping
            or sha256_file(output / name) != report["assignment_sha256"]):
        raise ValueError("OCR assignment or group mismatch")
    for key, filename, count_name in (("held_pages", "held-pages.jsonl", "held_for_review"),
                                      ("excluded_empty_pages", "excluded-empty-pages.jsonl", "excluded_empty")):
        if report[key] != {"path": evidence[filename]["path"], "count": manifest["counts"][count_name]}:
            raise ValueError(f"Incorrect OCR reference: {key}")
    counts = count_codes(expected)
    eligible = sum(counts[name] for name in ("proposed_train", "proposed_validation", "proposed_test"))
    ratios = {name: counts[name] / eligible for name in ("proposed_train", "proposed_validation", "proposed_test")}
    if eligible >= 100000 and any(abs(ratios[name] - target) > 0.005 for name, target in (
            ("proposed_train", 0.9), ("proposed_validation", 0.05), ("proposed_test", 0.05))):
        raise ValueError("OCR split ratios exceed 0.5 percentage point tolerance")
    verify_evidence(evidence, fingerprints)
    if sha256_file(path) != digest:
        raise ValueError("OCR proposal changed during validation")
    result = {
        "status": "verified-provisional-assignments-only", "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "proposal_manifest_sha256": digest,
        "counts": counts, "grouping": grouping, "eligible_working_pages": eligible, "ratios": ratios,
        "held_pages": manifest["counts"]["held_for_review"], "excluded_empty_pages": manifest["counts"]["excluded_empty"],
        "limitations": ["Verifies recorded document and checksum boundaries only, not related works, rights, privacy or leakage.",
                        "Database fingerprints are not atomic snapshots; source PDFs were not rehashed."],
    }
    write_json(destination, result)
    return result


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2 or sys.argv[1] not in ("propose", "validate"):
        raise SystemExit("Usage: python propose_ocr_split_references.py <propose|validate>")
    function = propose if sys.argv[1] == "propose" else validate
    print(json.dumps(function(INDEX, OUTPUT)))
