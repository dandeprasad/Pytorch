from __future__ import annotations

import csv
import json
from pathlib import Path


WORKSPACE = Path("E:/TeluguLLM")

DIRECTORIES = [
    "00_inbox",
    "01_raw",
    "02_extracted",
    "03_clean",
    "04_splits",
    "05_tokenizer",
    "06_runs",
    "07_evaluation",
    "manifests",
    "manifests/catalog",
    "rights",
    "rights/evidence",
    "checks",
    "logs",
]

SOURCES = [
    {
        "source_id": "huggingface-datasets",
        "source_name": "Hugging Face Telugu datasets",
        "source_root": "E:\\huggingface_datasets",
        "source_type": "dataset",
        "language": "te",
        "rights_status": "needs-review",
        "license_name": "",
        "license_url": "",
        "source_url": "https://huggingface.co/datasets",
        "revision": "",
        "downloaded_at": "",
        "checksum": "",
        "allowed_activities": "pending",
        "processing_status": "pending",
        "notes": "Individual Hugging Face dataset cards must be reviewed.",
    },
    {
        "source_id": "telugu-ebooks",
        "source_name": "Telugu ebooks",
        "source_root": "E:\\Telugu_Ebooks",
        "source_type": "ebooks",
        "language": "te",
        "rights_status": "needs-review",
        "license_name": "",
        "license_url": "",
        "source_url": "",
        "revision": "",
        "downloaded_at": "",
        "checksum": "",
        "allowed_activities": "pending",
        "processing_status": "pending",
        "notes": "Rights must be verified per collection and item.",
    },
    {
        "source_id": "ramayana-chaganti",
        "source_name": "Ramayana Chaganti audio",
        "source_root": "E:\\Ramayana_chaganti",
        "source_type": "audio-and-subtitles",
        "language": "te",
        "rights_status": "blocked",
        "license_name": "",
        "license_url": "",
        "source_url": "",
        "revision": "",
        "downloaded_at": "",
        "checksum": "",
        "allowed_activities": "none-until-approved",
        "processing_status": "pending",
        "notes": "Do not use for training without explicit permission.",
    },
    {
        "source_id": "ndl-resources",
        "source_name": "NDL resources",
        "source_root": "E:\\ndl_resources",
        "source_type": "pdf",
        "language": "te",
        "rights_status": "needs-review",
        "license_name": "",
        "license_url": "",
        "source_url": "",
        "revision": "",
        "downloaded_at": "",
        "checksum": "",
        "allowed_activities": "pending",
        "processing_status": "pending",
        "notes": "Verify NDLI item-level license and access terms.",
    },
    {
        "source_id": "ndli-telugu",
        "source_name": "NDLI Telugu",
        "source_root": "E:\\NDLI_Telugu",
        "source_type": "pending",
        "language": "te",
        "rights_status": "unknown",
        "license_name": "",
        "license_url": "",
        "source_url": "",
        "revision": "",
        "downloaded_at": "",
        "checksum": "",
        "allowed_activities": "none",
        "processing_status": "pending",
        "notes": "Source is currently empty or not populated.",
    },
    {
        "source_id": "transcripts",
        "source_name": "Transcripts",
        "source_root": "E:\\transcripts",
        "source_type": "text-and-metadata",
        "language": "te",
        "rights_status": "needs-review",
        "license_name": "",
        "license_url": "",
        "source_url": "",
        "revision": "",
        "downloaded_at": "",
        "checksum": "",
        "allowed_activities": "pending",
        "processing_status": "pending",
        "notes": "Transcript ownership and reuse terms must be verified.",
    },
    {
        "source_id": "kaggle",
        "source_name": "Kaggle archive",
        "source_root": "E:\\kaggale",
        "source_type": "kaggle-archive",
        "language": "te",
        "rights_status": "needs-review",
        "license_name": "",
        "license_url": "",
        "source_url": "",
        "revision": "",
        "downloaded_at": "",
        "checksum": "",
        "allowed_activities": "pending",
        "processing_status": "pending",
        "notes": "Record the Kaggle dataset license and terms.",
    },
]


SOURCE_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "Telugu training source manifest",
    "type": "object",
    "required": [
        "source_id", "source_name", "source_root", "source_type",
        "language", "rights_status", "license_name", "source_url",
        "downloaded_at", "processing_status",
    ],
    "properties": {
        "source_id": {"type": "string", "pattern": "^[a-z0-9-]+$"},
        "source_name": {"type": "string"},
        "source_root": {"type": "string"},
        "source_type": {"type": "string"},
        "language": {"type": "string", "const": "te"},
        "rights_status": {
            "type": "string",
            "enum": ["approved", "needs-review", "blocked", "unknown"],
        },
        "license_name": {"type": "string"},
        "license_url": {"type": ["string", "null"]},
        "source_url": {"type": ["string", "null"]},
        "revision": {"type": "string"},
        "downloaded_at": {"type": "string"},
        "checksum": {"type": "string"},
        "allowed_activities": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": ["pretraining", "tokenizer", "sft", "preference", "rl", "evaluation"],
            },
        },
        "processing_status": {
            "type": "string",
            "enum": ["pending", "extracting", "cleaning", "splitting", "ready", "blocked"],
        },
        "notes": {"type": "string"},
    },
}


def main() -> None:
    for directory in DIRECTORIES:
        (WORKSPACE / directory).mkdir(parents=True, exist_ok=True)

    with (WORKSPACE / "manifests" / "source_registry.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SOURCES[0]))
        writer.writeheader()
        writer.writerows(SOURCES)

    with (WORKSPACE / "manifests" / "source_registry.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump({"sources": SOURCES}, handle, ensure_ascii=False, indent=2)

    with (WORKSPACE / "manifests" / "source_manifest.schema.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(SOURCE_SCHEMA, handle, ensure_ascii=False, indent=2)

    template = {
        "source_id": "new-source-id",
        "source_name": "New source name",
        "source_root": "E:\\path\\to\\source",
        "source_type": "pdf",
        "language": "te",
        "rights_status": "needs-review",
        "license_name": "",
        "license_url": "",
        "source_url": "",
        "revision": "",
        "downloaded_at": "",
        "checksum": "",
        "allowed_activities": [],
        "processing_status": "pending",
        "notes": "",
    }
    with (WORKSPACE / "manifests" / "catalog" / "source-template.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(template, handle, ensure_ascii=False, indent=2)

    readme = """# TeluguLLM Data Workspace

This is the persistent source registry and processing workspace.

## Rules

1. Never modify files under `01_raw`.
2. Put generated text in `02_extracted`.
3. Put approved and cleaned purpose-specific data in `03_clean`.
4. Put train, validation, and test records in `04_splits`.
5. Put tokenizer artifacts in `05_tokenizer`.
6. Put run outputs in `06_runs`.
7. Put held-out evaluation data only in `07_evaluation`.
8. Do not train on a source unless its rights status is `approved`.

## Adding a source

1. Copy `manifests/catalog/source-template.json`.
2. Rename it using the source ID, for example `telugu-news-v1.json`.
3. Save it in `manifests/catalog/`.
4. Add evidence to `rights/evidence/<source-id>/`.
5. Add an SHA-256 checksum to `checks/`.
6. Update `manifests/source_registry.csv` and `source_registry.json`.

## Rights status

- `approved`: clear rights for explicitly recorded activities.
- `needs-review`: license or permission is not yet verified.
- `blocked`: rights prohibit use or ownership is unknown.
- `unknown`: source provenance has not been established.

## Activity permissions

Use only these values:

- `pretraining`
- `tokenizer`
- `sft`
- `preference`
- `rl`
- `evaluation`
"""
    (WORKSPACE / "README.md").write_text(readme, encoding="utf-8")

    print(WORKSPACE)
    print("Created source registry, JSON schema, template, and README.")


if __name__ == "__main__":
    main()
