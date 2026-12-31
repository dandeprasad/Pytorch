"""Screen Telugu History passages by Telugu letters and combining marks."""

from __future__ import annotations

import argparse
import json
import tempfile
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from prepare_sangraha_documents import sha256_file
from prepare_telugu_history_pilot import REQUIRED


EXTRA_FIELDS = {
    "source_file", "source_row", "telugu_letters_marks", "all_letters_marks",
}


def classify(text: str | None) -> tuple[str, int, int]:
    telugu = 0
    total = 0
    for char in text or "":
        if unicodedata.category(char)[0] in ("L", "M"):
            total += 1
            if "\u0c00" <= char <= "\u0c7f":
                telugu += 1
    if telugu == 0:
        return "skipped_no_telugu", telugu, total
    if 5 * telugu > 2 * total:
        return "accepted", telugu, total
    return "pending", telugu, total


def prepare(input_files: list[Path], output_dir: Path) -> Path:
    if output_dir.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite: {output_dir}")
    if not input_files:
        raise ValueError("Provide at least one source file")
    if len({file.resolve() for file in input_files}) != len(input_files):
        raise ValueError("Duplicate source file")
    if len({file.name.casefold() for file in input_files}) != len(input_files):
        raise ValueError("Source filenames must be distinct")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=output_dir.name + ".building-", dir=output_dir.parent
    ) as temp:
        staging = Path(temp)
        files = []
        total_counts: Counter[str] = Counter()
        for input_file in input_files:
            input_hash = sha256_file(input_file)
            source = pq.ParquetFile(input_file)
            schema = source.schema_arrow
            if not REQUIRED.issubset(schema.names) or EXTRA_FIELDS.intersection(schema.names):
                raise ValueError(f"Unexpected source schema: {input_file}")
            if not pa.types.is_string(schema.field("text").type):
                raise ValueError(f"Source text is not a string column: {input_file}")
            output_schema = (
                schema.append(pa.field("source_file", pa.string()))
                .append(pa.field("source_row", pa.int64()))
                .append(pa.field("telugu_letters_marks", pa.int64()))
                .append(pa.field("all_letters_marks", pa.int64()))
            )
            paths = {
                "accepted": staging / f"{input_file.stem}-accepted.parquet",
                "pending": staging / f"{input_file.stem}-pending.parquet",
            }
            counts: Counter[str] = Counter()
            source_row = 0
            with pq.ParquetWriter(paths["accepted"], output_schema, compression="zstd") as accepted, \
                    pq.ParquetWriter(paths["pending"], output_schema, compression="zstd") as pending:
                for batch in source.iter_batches(batch_size=1024):
                    texts = batch.column(batch.schema.get_field_index("text")).to_pylist()
                    results = [classify(text) for text in texts]
                    counts.update(category for category, _, _ in results)
                    expanded = (
                        batch.append_column("source_file", pa.array([input_file.name] * len(texts)))
                        .append_column("source_row", pa.array(
                            range(source_row, source_row + len(texts)), type=pa.int64()
                        ))
                        .append_column("telugu_letters_marks", pa.array(
                            [telugu for _, telugu, _ in results], type=pa.int64()
                        ))
                        .append_column("all_letters_marks", pa.array(
                            [total for _, _, total in results], type=pa.int64()
                        ))
                    )
                    for category, writer in (("accepted", accepted), ("pending", pending)):
                        indices = [i for i, result in enumerate(results) if result[0] == category]
                        if indices:
                            writer.write_batch(expanded.take(indices))
                    source_row += len(texts)
            if source_row != source.metadata.num_rows or sum(counts.values()) != source_row:
                raise RuntimeError(f"Row counts do not match for {input_file}")
            if sha256_file(input_file) != input_hash:
                raise RuntimeError(f"Source changed while screening: {input_file}")
            counts_dict = {
                "input_rows": source_row, "accepted": counts["accepted"],
                "pending": counts["pending"], "skipped_no_telugu": counts["skipped_no_telugu"],
            }
            total_counts.update(counts_dict)
            files.append({
                "input_file": str(input_file), "observed_input_sha256": input_hash,
                "counts": counts_dict,
                "outputs": {
                    key: {"file": path.name, "sha256": sha256_file(path)}
                    for key, path in paths.items()
                },
            })
            print(f"{input_file.name}: {counts_dict}", flush=True)

        manifest = {
            "source_id": "telugu-history-public-domain",
            "status": "character-screened-candidate-pending-review",
            "training_ready": False,
            "complete_source": False,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "unicode_database_version": unicodedata.unidata_version,
            "rule": {
                "denominator": "Unicode letter (L*) and combining mark (M*) code points in all scripts.",
                "numerator": "Those code points in the Telugu Unicode block U+0C00 through U+0C7F.",
                "accepted": "More than 40% Telugu numerator / denominator.",
                "pending": "Telugu numerator is nonzero and the percentage is at most 40%.",
                "skipped_no_telugu": "No Telugu-block letters or combining marks, including empty text.",
            },
            "counts": dict(total_counts),
            "files": files,
            "limitations": [
                "Character ratio is not verified language identification or an OCR quality measure.",
                "Source-provided script labels are preserved but do not determine screening.",
                "Original fields and source files are unchanged; skipped rows remain in the original files.",
                "Observed input hashes detect changes during this run but are not independently authenticated.",
                "Rights, privacy, OCR, language, duplicates and leakage still require review.",
                "No translation, source-group split, tokenizer or training was performed.",
            ],
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(output_dir)
    print(f"Screened candidate: {output_dir}", flush=True)
    print(f"Totals: {dict(total_counts)}", flush=True)
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("input_files", nargs="+", type=Path)
    args = parser.parse_args()
    prepare(args.input_files, args.output_dir)
