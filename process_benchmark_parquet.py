from __future__ import annotations

import hashlib
import json
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq


SOURCE = Path(r"E:\huggingface_datasets\telugu\Indic-Benchmark\telugu-arc-c-2.5k")
WORKSPACE = Path(r"E:\TeluguLLM")
OUTPUT_DIR = WORKSPACE / "07_evaluation" / "indic-benchmark-telugu-arc"
CATALOG_DIR = WORKSPACE / "manifests" / "catalog"
EVIDENCE_DIR = WORKSPACE / "rights" / "evidence" / "indic-benchmark-telugu-arc"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    for directory in (OUTPUT_DIR, CATALOG_DIR, EVIDENCE_DIR, WORKSPACE / "checks"):
        directory.mkdir(parents=True, exist_ok=True)
    files = sorted(SOURCE.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files in {SOURCE}")

    output = OUTPUT_DIR / "records.jsonl"
    sample_output = OUTPUT_DIR / "samples.jsonl"
    sample_count = 0
    row_count = 0
    checksums = []

    with output.open("w", encoding="utf-8", newline="\n") as target, \
         sample_output.open("w", encoding="utf-8", newline="\n") as samples:
        for parquet_file in files:
            checksums.append({
                "path": str(parquet_file),
                "sha256": sha256(parquet_file),
                "bytes": parquet_file.stat().st_size,
            })
            parquet = pq.ParquetFile(parquet_file)
            for batch in parquet.iter_batches(batch_size=10_000):
                for record in batch.to_pylist():
                    row_count += 1
                    clean = {}
                    for key, value in record.items():
                        if isinstance(value, str):
                            clean[key] = unicodedata.normalize("NFC", value)
                        else:
                            clean[key] = value
                    line = json.dumps(clean, ensure_ascii=False)
                    target.write(line + "\n")
                    if sample_count < 100:
                        samples.write(line + "\n")
                        sample_count += 1

    checksum_output = WORKSPACE / "checks" / "indic-benchmark-telugu-arc.sha256"
    checksum_output.write_text(
        "".join(f"{item['sha256']}  {item['path']}\n" for item in checksums),
        encoding="utf-8",
    )
    evidence = (
        "# Telugu ARC benchmark evidence\n\n"
        "Rights status: needs-review. Verify benchmark license and upstream source terms "
        "before any use beyond local evaluation development.\n"
    )
    EVIDENCE_DIR.joinpath("evidence.md").write_text(evidence, encoding="utf-8")

    manifest = {
        "source_id": "indic-benchmark-telugu-arc",
        "source_name": "Indic-Benchmark Telugu ARC",
        "source_root": str(SOURCE),
        "source_type": "evaluation-benchmark",
        "language": "te",
        "rights_status": "needs-review",
        "commercial_use": None,
        "license_name": "",
        "license_url": "",
        "source_url": "",
        "revision": "",
        "downloaded_at": "2026-12-23",
        "checksum": str(checksum_output),
        "allowed_activities": ["evaluation"],
        "allowed_commercial_activities": [],
        "processing_status": "ready",
        "notes": "Held-out benchmark only. Do not include in training, SFT, preference, or RL.",
        "extraction": {
            "format": "parquet",
            "input_files": len(files),
            "records": row_count,
            "output": str(output),
            "samples": str(sample_output),
            "normalization": "NFC",
            "deduplicated_exact": False,
            "isolated_from_training": True,
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_output = CATALOG_DIR / "indic-benchmark-telugu-arc-v1.json"
    manifest_output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"records": row_count, "manifest": str(manifest_output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
