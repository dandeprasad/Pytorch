"""Build a review-only OCR page index that excludes recorded empty pages."""

import json
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from audit_ocr_readiness import document_flags, fingerprint
from ocr_review_server import Catalog
from prepare_indiccorpv2_candidate import sha256_file, write_json


WORKSPACE = Path(r"E:\TeluguLLM")
AUDIT = WORKSPACE / "manifests" / "ocr-readiness-audit-2026-12-31.json"
VALIDATION = WORKSPACE / "manifests" / "ocr-readiness-audit-2026-12-31.validation.json"
OUTPUT = WORKSPACE / "manifests" / "ocr-working-page-index-2026-12-31"


def disposition(status, flags):
    if status in {"empty", "ocr_empty"}:
        return "excluded_empty"
    if status not in {"text", "ocr", "native_text"} or set(flags) - {"empty_pages"}:
        return "held_for_review"
    return "working_index"


def page_database(document, number):
    if document["kind"] == "Collection tracker":
        if len(document["parts"]) != 1:
            raise ValueError(f"Unexpected tracker parts: {document['id']}")
        return document["parts"][0][2]
    matches = [path for first, last, path in document["parts"]
               if last is not None and first <= number <= last]
    if len(matches) != 1:
        raise ValueError(f"Ambiguous ebook page assignment: {document['id']}:{number}")
    return matches[0]


def build(workspace=WORKSPACE, audit_path=AUDIT, validation_path=VALIDATION, output=OUTPUT):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if (audit["training_ready"] is not False or validation["status"] != "passed"
            or validation["audit_sha256"] != sha256_file(audit_path)):
        raise ValueError("OCR readiness audit is not validated")
    catalog = Catalog(workspace)
    databases = sorted({part[2] for document in catalog.documents.values() for part in document["parts"]})
    before = [fingerprint(path) for path in databases]
    if before != audit["database_fingerprints"]:
        raise ValueError("OCR database fingerprints changed since the readiness audit")
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    print(f"Writing page index to {stage}", flush=True)
    totals = Counter()
    collection_counts = {}
    with (stage / "working-pages.jsonl").open("x", encoding="utf-8", newline="\n") as working, \
            (stage / "excluded-empty-pages.jsonl").open("x", encoding="utf-8", newline="\n") as excluded, \
            (stage / "held-pages.jsonl").open("x", encoding="utf-8", newline="\n") as held:
        targets = {"working_index": working, "excluded_empty": excluded, "held_for_review": held}
        for index, document in enumerate(sorted(catalog.documents.values(), key=lambda item: item["id"]), 1):
            details = catalog.details(document)
            flags, _ = document_flags(details)
            kind = document["kind"]
            if kind not in collection_counts:
                collection_counts[kind] = Counter()
            counts = collection_counts[kind]
            counts["documents"] += 1
            for page in details["pages"]:
                bucket = disposition(page["status"], flags)
                row = {
                    "document_id": document["id"],
                    "kind": kind,
                    "source_sha256": document["sha256"],
                    "source_database": str(page_database(document, page["page_number"])),
                    "page_number": page["page_number"],
                    "recorded_status": page["status"],
                    "document_findings": flags,
                }
                if kind == "Ebooks":
                    row["book_id"] = document["book_id"]
                else:
                    row["historical_source_path"] = document["source_path"]
                targets[bucket].write(json.dumps(row, ensure_ascii=False) + "\n")
                totals[bucket] += 1
                totals["recorded_pages"] += 1
                counts[bucket] += 1
                counts["recorded_pages"] += 1
            if index % 500 == 0:
                print(f"Indexed {index} of {len(catalog.documents)} documents", flush=True)
    if [fingerprint(path) for path in databases] != before:
        raise ValueError("OCR database fingerprints changed during indexing")
    for kind, counts in collection_counts.items():
        prior = audit["collections"][kind]["counts"]
        if counts["documents"] != prior["documents"] or counts["recorded_pages"] != prior["recorded_pages"]:
            raise ValueError(f"OCR index totals do not reconcile for {kind}")
    manifest = {
        "status": "review-only-page-index",
        "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "readiness_audit": str(audit_path),
        "readiness_audit_sha256": sha256_file(audit_path),
        "readiness_validation": str(validation_path),
        "readiness_validation_sha256": sha256_file(validation_path),
        "preparation_script": str(Path(__file__).resolve()),
        "preparation_script_sha256": sha256_file(Path(__file__)),
        "counts": dict(totals),
        "collections": {key: dict(value) for key, value in collection_counts.items()},
        "outputs": {name: {"sha256": sha256_file(stage / name)}
                    for name in ("working-pages.jsonl", "excluded-empty-pages.jsonl", "held-pages.jsonl")},
        "processing": [
            "Exclude page records with status empty or ocr_empty from the working index.",
            "Hold other pages when the document has source or page metadata findings, or the page status is not usable.",
            "Preserve page references only; do not copy OCR text or modify input databases.",
        ],
        "limitations": [
            "Recorded empty status does not prove the source image is visually blank.",
            "Exclusions apply to this index only, not the original databases or other consumers.",
            "The working index is not clean text or a training split and does not approve any source.",
            "Missing page records are not indexed; rights, text quality, privacy and leakage remain unresolved.",
            "Database size and modification time checks do not provide an atomic multi-database snapshot.",
        ],
    }
    write_json(stage / "manifest.json", manifest)
    stage.rename(output)
    print(json.dumps(manifest["counts"]), flush=True)
    return manifest


if __name__ == "__main__":
    build()
