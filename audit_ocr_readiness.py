"""Audit OCR document completeness and select review references without text."""

import json
import random
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from ocr_review_server import Catalog, readonly


WORKSPACE = Path(r"E:\TeluguLLM")
OUTPUT = WORKSPACE / "manifests" / "ocr-readiness-audit-2026-12-31.json"
SEED = "2026-12-31-ocr-readiness-v1"
PAGE_STATUSES = {"text", "ocr", "native_text", "empty", "ocr_empty", "error"}


def document_flags(details):
    flags = []
    if not details["source_exists"]:
        flags.append("source_file_missing")
    expected = details["expected_pages"]
    pages = details["pages"]
    if expected is None:
        flags.append("unknown_expected_page_count")
    else:
        if details["available_pages"] < expected:
            flags.append("missing_page_records")
        if details["available_pages"] > expected or any(p["page_number"] < 1 or p["page_number"] > expected for p in pages):
            flags.append("out_of_range_or_extra_page_records")
    statuses = Counter(page["status"] for page in pages)
    if statuses["error"]:
        flags.append("error_pages")
    if statuses["empty"] or statuses["ocr_empty"]:
        flags.append("empty_pages")
    if set(statuses) - PAGE_STATUSES:
        flags.append("unexpected_page_status")
    if details["source_status"] is not None and details["source_status"] != "complete":
        flags.append("source_incomplete")
    return flags, statuses


def fingerprint(path):
    paths = (path, path.with_name(path.name + "-wal"))
    result = []
    for item in paths:
        if item.exists():
            stat = item.stat()
            result.append({"path": str(item), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
        else:
            result.append({"path": str(item), "missing": True})
    return result


def audit(workspace=WORKSPACE, output=OUTPUT):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    catalog = Catalog(workspace)
    databases = sorted({part[2] for document in catalog.documents.values() for part in document["parts"]})
    before = [fingerprint(path) for path in databases]
    decisions = {}
    review_path = workspace / "07_evaluation" / "ocr-review" / "reviews.sqlite"
    if review_path.is_file():
        with closing(readonly(review_path)) as db:
            decisions = {row["document_id"]: dict(row) for row in db.execute(
                "SELECT document_id, decision, source_sha256 FROM reviews"
            )}
    categories = defaultdict(list)
    totals = defaultdict(Counter)
    for index, document in enumerate(sorted(catalog.documents.values(), key=lambda item: item["id"]), 1):
        details = catalog.details(document)
        flags, statuses = document_flags(details)
        decision = decisions.get(document["id"])
        if decision and decision["source_sha256"] != document["sha256"]:
            flags.append("review_source_checksum_changed")
        entry = {
            "document_id": document["id"],
            "collection": document["collection"],
            "source_file": details["source_file"],
            "source_sha256": document["sha256"],
            "expected_pages": details["expected_pages"],
            "recorded_pages": details["available_pages"],
            "page_status_counts": dict(statuses),
            "flags": flags,
            "recorded_review_decision": decision["decision"] if decision else None,
        }
        kind = document["kind"]
        categories[kind].append(entry)
        totals[kind]["documents"] += 1
        if details["expected_pages"] is None:
            totals[kind]["documents_with_unknown_page_count"] += 1
        else:
            totals[kind]["expected_pages_for_known_counts"] += details["expected_pages"]
        totals[kind]["recorded_pages"] += details["available_pages"]
        if flags:
            totals[kind]["documents_with_findings"] += 1
            totals[kind].update(flags)
        if decision:
            totals[kind]["documents_with_recorded_decisions"] += 1
        if index % 500 == 0:
            print(f"Checked {index} of {len(catalog.documents)} OCR documents", flush=True)
    after = [fingerprint(path) for path in databases]
    if before != after:
        raise ValueError("An OCR database or WAL changed during the audit; no report was written")
    results = {}
    for kind, entries in sorted(categories.items()):
        found = [entry for entry in entries if entry["flags"]]
        all_sample = random.Random(f"{SEED}:{kind}:all").sample(entries, min(100, len(entries)))
        flagged_sample = random.Random(f"{SEED}:{kind}:flagged").sample(found, min(20, len(found)))
        results[kind] = {
            "counts": dict(totals[kind]),
            "sample": sorted(all_sample, key=lambda x: x["document_id"]),
            "flagged_sample": sorted(flagged_sample, key=lambda x: x["document_id"]),
            "findings": found,
        }
    result = {
        "status": "review-only",
        "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "review_store_present": review_path.is_file(),
        "sampling": {"seed": SEED, "method": "Uniform sampling without replacement within each OCR kind",
                     "record_limit": 100, "flagged_limit": 20, "sample_selection_is_not_human_review": True},
        "database_fingerprints": before,
        "collections": results,
        "limitations": [
            "The existing reviewer reconciles source assignments and split ledgers; original source PDFs are not rehashed here.",
            "Database size and modification times are checked around the scan, not an atomic multi-database snapshot.",
            "Empty pages and recorded errors need review; no OCR text or page image is included in this report.",
            "Page metadata does not establish text quality, source rights, privacy, duplicates or benchmark separation.",
            "No new human review decision, training approval or split is created.",
        ],
    }
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return result


if __name__ == "__main__":
    report = audit()
    print(json.dumps({key: value["counts"] for key, value in report["collections"].items()}))
