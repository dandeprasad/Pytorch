"""Screen OCR split references against their recorded database text."""

import json
import tempfile
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from audit_privacy_indicators import indicators
from ocr_review_server import readonly
from prepare_indiccorpv2_candidate import quality_flags, sha256_file, write_json
from propose_ocr_split_references import (
    CODES, INDEX, OUTPUT as PROPOSAL, expected_assignments, read_evidence, verify_evidence,
)


OUTPUT = PROPOSAL.parent / "ocr-text-screened-proposal-2026-12-31"


def page_flags(reference, db):
    kind, status = reference["kind"], reference["recorded_status"]
    if kind == "Ebooks" and status == "text":
        rows = db.execute(
            "SELECT status, text, error FROM pages WHERE book_id=? AND page_number=?",
            (reference["book_id"], reference["page_number"]),
        ).fetchall()
    elif kind == "Collection tracker" and status in ("native_text", "ocr"):
        column = "native_text" if status == "native_text" else "ocr_text"
        rows = db.execute(
            f"SELECT status, {column}, error FROM pages WHERE source_path=? AND page_number=?",
            (reference["historical_source_path"], reference["page_number"]),
        ).fetchall()
    else:
        raise ValueError(f"Unexpected OCR kind or status: {kind}, {status}")
    if len(rows) != 1 or rows[0][0] != status:
        raise ValueError("Missing, duplicate or changed OCR page")
    _, text, error = rows[0]
    flags = []
    if error:
        flags.append("recorded_error")
    if not isinstance(text, str) or not text.strip():
        flags.append("empty_selected_text")
    else:
        flags.extend(quality_flags(text.encode("utf-8")))
        flags.extend(indicators(text))
    return sorted(set(flags))


def inputs(index, proposal):
    manifest, evidence, fingerprints = read_evidence(index)
    path = proposal / "manifest.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    valid_path = proposal / "validation.json"
    valid = json.loads(valid_path.read_text(encoding="utf-8"))
    if (report["status"] != "proposed-reference-assignments-only"
            or report["training_ready"] is not False or report["evidence"] != evidence
            or report["codes"] != CODES or valid["status"] != "verified-provisional-assignments-only"
            or valid["training_ready"] is not False or valid["proposal_manifest_sha256"] != sha256_file(path)):
        raise ValueError("OCR proposal evidence or validation mismatch")
    assignment_name = report["assignment_file"]
    if Path(assignment_name).name != assignment_name:
        raise ValueError("Invalid OCR assignment file")
    assignment = proposal / assignment_name
    if sha256_file(assignment) != report["assignment_sha256"]:
        raise ValueError("OCR assignment checksum mismatch")
    expected, grouping = expected_assignments(index, manifest)
    table = pq.read_table(assignment)
    if (table.column_names != ["assignment"] or table.column("assignment").to_pylist() != list(expected)
            or report["grouping"] != grouping):
        raise ValueError("OCR proposal assignments do not match index")
    for key, file in (("proposal", path), ("proposal_validation", valid_path), ("assignment", assignment)):
        evidence[key] = {"path": str(file), "sha256": sha256_file(file)}
    return manifest, evidence, fingerprints, expected


def scan(index, codes, findings_path):
    counts = Counter()
    flagged_groups = set()
    groups = []
    with ExitStack() as stack:
        reader = stack.enter_context((index / "working-pages.jsonl").open(encoding="utf-8"))
        findings = stack.enter_context(findings_path.open("x", encoding="utf-8", newline="\n"))
        databases = {}
        for number, line in enumerate(reader, 1):
            if number > len(codes):
                raise ValueError("Extra OCR reference")
            reference = json.loads(line)
            source = reference["source_database"]
            if source not in databases:
                db = readonly(Path(source))
                stack.callback(db.close)
                databases[source] = db
            flags = page_flags(reference, databases[source])
            group = reference["source_sha256"]
            groups.append(group)
            counts["pages_checked"] += 1
            if flags:
                flagged_groups.add(group)
                counts["pages_with_findings"] += 1
                counts.update(flags)
                findings.write(json.dumps({"index_row": number, "flags": flags}) + "\n")
        if counts["pages_checked"] != len(codes):
            raise ValueError("OCR reference count mismatch")
    result = bytearray(3 if group in flagged_groups else code for group, code in zip(groups, codes))
    counts["flagged_checksum_groups"] = len(flagged_groups)
    counts["pages_held_by_screen"] = sum(
        code != 3 and screened == 3 for code, screened in zip(codes, result)
    )
    return result, dict(counts)


def build(index=INDEX, proposal=PROPOSAL, output=OUTPUT):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    manifest, evidence, fingerprints, codes = inputs(index, proposal)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as temp:
        stage = Path(temp)
        screened, counts = scan(index, codes, stage / "findings.jsonl")
        assignment = stage / "working-pages.assignments.parquet"
        pq.write_table(pa.table({"assignment": pa.array(screened, type=pa.uint8())}), assignment, compression="zstd")
        verify_evidence(evidence, fingerprints)
        report = {
            "status": "review-only-text-screened-reference-assignments",
            "training_ready": False,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "evidence": evidence,
            "codes": CODES,
            "counts": counts,
            "assignments": {name: screened.count(code) for name, code in CODES.items()},
            "findings": {"file": "findings.jsonl", "sha256": sha256_file(stage / "findings.jsonl")},
            "assignment": {"file": assignment.name, "sha256": sha256_file(assignment)},
            "held_pages_outside_index": manifest["counts"]["held_for_review"],
            "recorded_empty_pages_outside_index": manifest["counts"]["excluded_empty"],
            "limitations": [
                "Reference assignments only; no OCR text is copied or approved for training.",
                "The full recorded source-checksum group is held if any working page has a screening finding.",
                "Quality and contact indicators are limited and may have false positives and false negatives.",
                "Recorded source checksums were not recomputed; database fingerprints are not atomic snapshots.",
                "Per-item rights, attribution, image review, related works, privacy and cross-source leakage remain unresolved.",
            ],
        }
        write_json(stage / "manifest.json", report)
        stage.rename(output)
    return report


def validate(index=INDEX, proposal=PROPOSAL, output=OUTPUT):
    target = output / "validation.json"
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite: {target}")
    path = output / "manifest.json"
    digest = sha256_file(path)
    report = json.loads(path.read_text(encoding="utf-8"))
    manifest, evidence, fingerprints, codes = inputs(index, proposal)
    if (report["status"] != "review-only-text-screened-reference-assignments"
            or report["training_ready"] is not False or report["evidence"] != evidence
            or report["codes"] != CODES
            or report["held_pages_outside_index"] != manifest["counts"]["held_for_review"]
            or report["recorded_empty_pages_outside_index"] != manifest["counts"]["excluded_empty"]):
        raise ValueError("OCR screened proposal evidence mismatch")
    with tempfile.TemporaryDirectory(prefix="ocr-text-validation-") as temp:
        findings = Path(temp) / "findings.jsonl"
        screened, counts = scan(index, codes, findings)
        expected_counts = {name: screened.count(code) for name, code in CODES.items()}
        assignment = output / report["assignment"]["file"]
        stored_findings = output / report["findings"]["file"]
        if (assignment.name != report["assignment"]["file"]
                or stored_findings.name != report["findings"]["file"]
                or sha256_file(assignment) != report["assignment"]["sha256"]
                or sha256_file(stored_findings) != report["findings"]["sha256"]
                or sha256_file(findings) != report["findings"]["sha256"]
                or counts != report["counts"] or expected_counts != report["assignments"]):
            raise ValueError("OCR screened output mismatch")
        table = pq.read_table(assignment)
        if table.column_names != ["assignment"] or table.column("assignment").to_pylist() != list(screened):
            raise ValueError("OCR screened assignments mismatch")
    verify_evidence(evidence, fingerprints)
    if sha256_file(path) != digest:
        raise ValueError("OCR screened proposal changed during validation")
    result = {"status": "verified-review-only", "training_ready": False,
              "manifest_sha256": digest, "counts": counts, "assignments": expected_counts}
    write_json(target, result)
    return result


if __name__ == "__main__":
    report = build()
    print(json.dumps(report["counts"]), flush=True)
    print(json.dumps(validate()), flush=True)
