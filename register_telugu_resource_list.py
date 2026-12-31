from __future__ import annotations

import csv
import json
from pathlib import Path


WORKSPACE = Path(r"E:\TeluguLLM")
REGISTRY_JSON = WORKSPACE / "manifests" / "source_registry.json"
REGISTRY_CSV = WORKSPACE / "manifests" / "source_registry.csv"

ENTRIES = [
    {
        "source_id": "project-gutenberg-telugu",
        "source_name": "Project Gutenberg Telugu ebooks",
        "source_root": r"E:\Telugu_Ebooks",
        "source_type": "epub",
        "language": "te",
        "rights_status": "approved",
        "license_name": "US public domain / Project Gutenberg permission",
        "license_url": "https://www.gutenberg.org/policy/permission.html",
        "source_url": "https://www.gutenberg.org/browse/languages/te.html.utf8",
        "revision": "",
        "downloaded_at": "2026-12-23",
        "checksum": r"E:\TeluguLLM\checks\project-gutenberg-telugu.sha256",
        "allowed_activities": "pretraining;tokenizer;sft;preference;rl;evaluation",
        "processing_status": "ready",
        "notes": "Six downloadable Telugu EPUBs processed. Confirm jurisdiction-specific rules outside US.",
    },
    {
        "source_id": "internet-archive-telugu",
        "source_name": "Internet Archive Telugu books",
        "source_root": r"E:\Telugu_Ebooks\IA_Public_Licensed_Full",
        "source_type": "books-scans",
        "language": "te",
        "rights_status": "mixed-item-review",
        "license_name": "Item-level license",
        "license_url": "https://archive.org/details/booksbylanguage_telugu",
        "source_url": "https://archive.org/details/booksbylanguage_telugu",
        "revision": "",
        "downloaded_at": "2026-12-23",
        "checksum": "",
        "allowed_activities": "only-approved-items",
        "processing_status": "pending",
        "notes": "Public-domain collection processed separately. Review borrow-only and item-specific restrictions.",
    },
    {
        "source_id": "telugu-history-library",
        "source_name": "Telugu History Library",
        "source_root": r"E:\Telugu_Ebooks\Telugu_History_Dataset",
        "source_type": "passages-and-scans",
        "language": "te",
        "rights_status": "approved",
        "license_name": "CC0-1.0 compilation; underlying public-domain texts",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "source_url": "https://teluguhistory.org/en/library/",
        "revision": "2026-12-10",
        "downloaded_at": "2026-12-23",
        "checksum": r"E:\TeluguLLM\checks\telugu-history-public-domain.sha256",
        "allowed_activities": "pretraining;tokenizer;sft;preference;rl;evaluation",
        "processing_status": "ready",
        "notes": "Passage text and provenance processed; embeddings excluded.",
    },
    {
        "source_id": "bharatavani-telugu",
        "source_name": "Bharatavani Telugu textbooks",
        "source_root": r"E:\incoming\bharatavani-telugu",
        "source_type": "textbooks",
        "language": "te",
        "rights_status": "needs-review",
        "license_name": "",
        "license_url": "",
        "source_url": "https://bharatavani.in/telugu/textbook",
        "revision": "",
        "downloaded_at": "",
        "checksum": "",
        "allowed_activities": "pending",
        "processing_status": "pending",
        "notes": "Verify item-level license and download terms before use.",
    },
    {
        "source_id": "wikimedia-telugu-wikisource-pdf",
        "source_name": "Wikimedia Commons Telugu Wikisource PDFs",
        "source_root": r"E:\incoming\wikimedia-telugu-wikisource-pdf",
        "source_type": "pdf",
        "language": "te",
        "rights_status": "needs-item-review",
        "license_name": "File-level license",
        "license_url": "https://commons.wikimedia.org/wiki/Category:Telugu_Wikisource_PDF_Books",
        "source_url": "https://commons.wikimedia.org/wiki/Category:Telugu_Wikisource_PDF_Books",
        "revision": "",
        "downloaded_at": "",
        "checksum": "",
        "allowed_activities": "pending",
        "processing_status": "pending",
        "notes": "29 files in category; inspect each file description and license before download/use.",
    },
    {
        "source_id": "ndl-telugu",
        "source_name": "National Digital Library of India Telugu",
        "source_root": r"E:\ndl_resources",
        "source_type": "aggregated-pdf-and-learning",
        "language": "te",
        "rights_status": "needs-item-review",
        "license_name": "Item-level access and rights",
        "license_url": "",
        "source_url": "https://www.ndl.gov.in/se_browse/inLanguage?inLanguage[]=tel",
        "revision": "",
        "downloaded_at": "",
        "checksum": "",
        "allowed_activities": "pending",
        "processing_status": "pending",
        "notes": "Download rights require item-level verification; account-dependent access.",
    },
    {
        "source_id": "koumudi-library",
        "source_name": "Koumudi Telugu Library",
        "source_root": r"E:\incoming\koumudi-library",
        "source_type": "novels-poetry-essays",
        "language": "te",
        "rights_status": "needs-item-review",
        "license_name": "Item-level",
        "license_url": "",
        "source_url": "https://www.koumudi.net/library.html",
        "revision": "",
        "downloaded_at": "",
        "checksum": "",
        "allowed_activities": "pending",
        "processing_status": "pending",
        "notes": "Verify the rights for each downloadable work; catalogue update needs confirmation.",
    },
]


def main() -> None:
    registry = json.loads(REGISTRY_JSON.read_text(encoding="utf-8"))
    ids = {entry["source_id"] for entry in ENTRIES}
    registry["sources"] = [
        source for source in registry["sources"]
        if source.get("source_id") not in ids
    ] + ENTRIES
    REGISTRY_JSON.write_text(
        json.dumps(registry, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    rows = list(csv.DictReader(REGISTRY_CSV.open("r", encoding="utf-8-sig", newline=""))) if REGISTRY_CSV.exists() else []
    rows = [row for row in rows if row.get("source_id") not in ids] + ENTRIES
    fields = list(ENTRIES[0].keys())
    with REGISTRY_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Added or refreshed {len(ENTRIES)} resource-list sources")


if __name__ == "__main__":
    main()
