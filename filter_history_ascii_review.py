"""Apply the approved ASCII-word filter to a separate Telugu History pilot candidate."""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

from create_history_quality_review import ASCII_WORD
from prepare_sangraha_documents import sha256_file


def prepare(pilot_dir: Path, output_dir: Path) -> Path:
    if output_dir.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite: {output_dir}")
    prior = json.loads((pilot_dir / "manifest.json").read_text(encoding="utf-8"))
    item = prior["outputs"]["telugu"]
    if Path(item["file"]).name != item["file"]:
        raise ValueError("Invalid Telugu pilot filename")
    input_file = pilot_dir / item["file"]
    expected_hash = item["sha256"]
    if sha256_file(input_file) != expected_hash:
        raise ValueError(f"Pilot checksum mismatch: {input_file}")
    source = pq.ParquetFile(input_file)
    if source.metadata.num_rows != prior["counts"]["telugu_rows"]:
        raise ValueError("Pilot row count does not match the manifest")
    if not {"text", "script"}.issubset(source.schema_arrow.names):
        raise ValueError("Pilot lacks text or source script label")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=output_dir.name + ".building-", dir=output_dir.parent
    ) as temporary:
        staging = Path(temporary)
        paths = {
            "retained": staging / "telugu-retained.parquet",
            "excluded": staging / "ascii-over-20-excluded.parquet",
        }
        counts = {"retained": 0, "excluded": 0}
        with pq.ParquetWriter(paths["retained"], source.schema_arrow, compression="zstd") as kept, \
                pq.ParquetWriter(paths["excluded"], source.schema_arrow, compression="zstd") as removed:
            for batch in source.iter_batches(batch_size=1024):
                texts = batch.column(batch.schema.get_field_index("text")).to_pylist()
                labels = batch.column(batch.schema.get_field_index("script")).to_pylist()
                if any(label != "telugu" for label in labels) or any(
                    not isinstance(text, str) for text in texts
                ):
                    raise ValueError("Expected Telugu-labeled passages with text")
                indices = {"retained": [], "excluded": []}
                for index, text in enumerate(texts):
                    key = "excluded" if len(ASCII_WORD.findall(text)) > 20 else "retained"
                    indices[key].append(index)
                for key, writer in (("retained", kept), ("excluded", removed)):
                    counts[key] += len(indices[key])
                    if indices[key]:
                        writer.write_batch(batch.take(indices[key]))
        if sum(counts.values()) != source.metadata.num_rows:
            raise RuntimeError("Output counts do not match the input row count")
        if sha256_file(input_file) != expected_hash:
            raise RuntimeError("Pilot input changed during processing")
        manifest = {
            "source_id": prior["source_id"],
            "status": "pilot-quality-filtered-pending-review",
            "training_ready": False,
            "complete_source": False,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "input_file": str(input_file),
            "input_sha256": expected_hash,
            "counts": {"input_rows": source.metadata.num_rows, **counts},
            "outputs": {
                key: {"file": path.name, "sha256": sha256_file(path)}
                for key, path in paths.items()
            },
            "processing": [
                "Exclude passages with more than 20 ASCII letter sequences matching [A-Za-z]+.",
                "Keep excluded rows separately; preserve every field and the original input.",
                "Keep all other Telugu-labeled rows unchanged, including duplicates.",
                "This filter does not process the separately stored mixed-labeled passages.",
            ],
            "limitations": [
                "ASCII sequences are not a verified language or quality classification.",
                "Only one of nine source passage files was processed.",
                "Language, OCR, rights, privacy and leakage review remain necessary.",
                "No translation, source-group split, tokenizer or training was performed.",
            ],
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(output_dir)
    print(f"Quality-filtered candidate: {output_dir}")
    print(f"Retained: {counts['retained']:,}; excluded: {counts['excluded']:,}")
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    prepare(args.pilot_dir, args.output_dir)
