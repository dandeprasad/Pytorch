"""Separate the reviewed Telugu History pilot by its source script labels."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

from prepare_sangraha_documents import sha256_file


def prepare(pilot_dir: Path, output_dir: Path) -> Path:
    if output_dir.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite: {output_dir}")
    pilot = json.loads((pilot_dir / "manifest.json").read_text(encoding="utf-8"))
    filename = pilot["output_file"]
    if Path(filename).name != filename:
        raise ValueError("Invalid pilot output filename")
    input_file = pilot_dir / filename
    expected_hash = pilot["output_sha256"]
    if sha256_file(input_file) != expected_hash:
        raise ValueError(f"Pilot checksum mismatch: {input_file}")
    source = pq.ParquetFile(input_file)
    if "script" not in source.schema_arrow.names:
        raise ValueError("Pilot file lacks its source script label")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output_dir.name + ".building-", dir=output_dir.parent))
    print(f"Writing separated pilot to staging directory: {staging}", flush=True)
    paths = {
        "telugu": staging / "telugu.parquet",
        "mixed": staging / "mixed-pending-translation.parquet",
    }
    counts: Counter[str] = Counter()
    with pq.ParquetWriter(paths["telugu"], source.schema_arrow, compression="zstd") as telugu, \
            pq.ParquetWriter(paths["mixed"], source.schema_arrow, compression="zstd") as mixed:
        for batch in source.iter_batches(batch_size=1024):
            labels = batch.column(batch.schema.get_field_index("script")).to_pylist()
            unexpected = set(labels) - {"telugu", "mixed", "latin"}
            if unexpected:
                raise ValueError(f"Unexpected script labels; no output published: {unexpected}")
            counts.update(labels)
            for label, writer in (("telugu", telugu), ("mixed", mixed)):
                indices = [index for index, value in enumerate(labels) if value == label]
                if indices:
                    writer.write_batch(batch.take(indices))
    if sum(counts.values()) != source.metadata.num_rows:
        raise RuntimeError("Script-label counts do not match the input row count")
    if sha256_file(input_file) != expected_hash:
        raise RuntimeError("Pilot input changed during processing")
    manifest = {
        "source_id": "telugu-history-public-domain",
        "status": "pilot-pending-translation-and-review",
        "training_ready": False,
        "complete_source": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_file": str(input_file),
        "input_sha256": expected_hash,
        "counts": {
            "input_rows": source.metadata.num_rows,
            "telugu_rows": counts["telugu"],
            "mixed_pending_translation_rows": counts["mixed"],
            "latin_excluded_rows": counts["latin"],
        },
        "outputs": {
            label: {"file": path.name, "sha256": sha256_file(path)}
            for label, path in paths.items()
        },
        "processing": [
            "Separate records using the dataset's existing script labels; labels are not independently verified.",
            "Exclude latin-labeled records from this candidate only; the original pilot is unchanged.",
            "Preserve all fields and text in the Telugu and mixed output records.",
            "Keep mixed records separate pending translation; no translation was performed.",
        ],
        "limitations": [
            "Only one of nine source passage files was processed.",
            "All output requires language, OCR, rights, privacy and leakage review.",
            "No duplicates were removed; provenance from each retained record is preserved.",
            "No source-group split, tokenizer or training was performed.",
        ],
    }
    (staging / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    staging.rename(output_dir)
    print(f"Separated pilot complete: {output_dir}", flush=True)
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    prepare(args.pilot_dir, args.output_dir)
