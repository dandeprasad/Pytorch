"""Remove ASCII letter sequences from the approved Telugu History candidates."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from create_history_quality_review import ASCII_WORD
from prepare_sangraha_documents import sha256_file
from screen_history_telugu_ratio import classify


def prepare(screened_dir: Path, output_dir: Path, expected_modified: int) -> Path:
    if output_dir.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite: {output_dir}")
    manifest_path = screened_dir / "manifest.json"
    manifest_hash = sha256_file(manifest_path)
    prior = json.loads(manifest_path.read_text(encoding="utf-8"))
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=output_dir.name + ".building-", dir=output_dir.parent
    ) as temporary:
        staging = Path(temporary)
        total: Counter[str] = Counter()
        outputs = []
        input_hashes = []
        for item in prior["files"]:
            entry = item["outputs"]["accepted"]
            if Path(entry["file"]).name != entry["file"]:
                raise ValueError("Invalid accepted filename")
            source = screened_dir / entry["file"]
            if sha256_file(source) != entry["sha256"]:
                raise ValueError(f"Accepted checksum mismatch: {source}")
            parquet = pq.ParquetFile(source)
            schema = parquet.schema_arrow
            required = {
                "text", "source_file", "source_row", "telugu_letters_marks", "all_letters_marks",
            }
            if not required.issubset(schema.names) or {
                "original_all_letters_marks", "ascii_sequences_removed",
            }.intersection(schema.names):
                raise ValueError(f"Unexpected accepted schema: {source}")
            output_schema = (
                schema.append(pa.field("original_all_letters_marks", pa.int64()))
                .append(pa.field("ascii_sequences_removed", pa.int64()))
            )
            target = staging / f"{source.stem}-ascii-cleaned.parquet"
            counts: Counter[str] = Counter()
            with pq.ParquetWriter(target, output_schema, compression="zstd") as writer:
                for batch in parquet.iter_batches(batch_size=1024):
                    rows = batch.to_pylist()
                    for row in rows:
                        text = row["text"]
                        if not isinstance(text, str):
                            raise ValueError(f"Accepted passage lacks text: {source}")
                        category, telugu, original_total = classify(text)
                        if (
                            category != "accepted" or row["telugu_letters_marks"] != telugu
                            or row["all_letters_marks"] != original_total
                            or row["source_file"] != Path(item["input_file"]).name
                        ):
                            raise ValueError(f"Invalid accepted record in {source}")
                        sequences = ASCII_WORD.findall(text)
                        remove = len(sequences) > 20
                        removed_count = len(sequences) if remove else 0
                        removed_letters = sum(map(len, sequences)) if remove else 0
                        row["original_all_letters_marks"] = original_total
                        row["ascii_sequences_removed"] = removed_count
                        if remove:
                            row["text"] = ASCII_WORD.sub("", text)
                            row["all_letters_marks"] = original_total - removed_letters
                            after, after_telugu, after_total = classify(row["text"])
                            if (
                                after != "accepted" or after_telugu != telugu
                                or after_total != row["all_letters_marks"]
                            ):
                                raise RuntimeError(f"Post-removal counts do not match in {source}")
                        counts["input_rows"] += 1
                        counts["modified_rows"] += remove
                        counts["unchanged_rows"] += not remove
                        counts["ascii_sequences_removed"] += removed_count
                        counts["ascii_letters_removed"] += removed_letters
                    writer.write_table(pa.Table.from_pylist(rows, schema=output_schema))
            if counts["input_rows"] != item["counts"]["accepted"]:
                raise RuntimeError(f"Accepted row count mismatch: {source}")
            if sha256_file(source) != entry["sha256"]:
                raise RuntimeError(f"Accepted file changed during processing: {source}")
            totals = {
                key: counts[key] for key in (
                    "input_rows", "modified_rows", "unchanged_rows",
                    "ascii_sequences_removed", "ascii_letters_removed",
                )
            }
            total.update(totals)
            outputs.append({
                "input_file": str(source), "input_sha256": entry["sha256"],
                "output_file": target.name, "output_sha256": sha256_file(target),
                "counts": totals,
            })
            input_hashes.append((source, entry["sha256"]))
            print(f"{source.name}: {totals}", flush=True)

        if total["input_rows"] != prior["counts"]["accepted"]:
            raise RuntimeError("Total accepted row count mismatch")
        if total["modified_rows"] != expected_modified:
            raise ValueError(
                f"Expected {expected_modified} matching passages, found {total['modified_rows']}"
            )
        if sha256_file(manifest_path) != manifest_hash:
            raise RuntimeError("Screening manifest changed during processing")
        for path, digest in input_hashes:
            if sha256_file(path) != digest:
                raise RuntimeError(f"Accepted file changed during processing: {path}")
        report = {
            "source_id": prior["source_id"],
            "status": "ascii-removed-candidate-pending-review",
            "training_ready": False,
            "complete_source": False,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "input_manifest": str(manifest_path),
            "input_manifest_sha256": manifest_hash,
            "rule": (
                "For accepted passages containing more than 20 [A-Za-z]+ sequences, "
                "remove all [A-Za-z] characters. Leave all other characters unchanged."
            ),
            "metadata": (
                "all_letters_marks is updated for modified text; original_all_letters_marks "
                "preserves the input count, and ascii_sequences_removed records the edit."
            ),
            "counts": dict(total),
            "files": outputs,
            "limitations": [
                "This removes letters from English, names, transliteration and OCR noise alike.",
                "Other scripts, punctuation, digits and whitespace are preserved exactly.",
                "Passages with at most 20 ASCII sequences are unchanged.",
                "The source-provided words count and script label describe the original passage.",
                "Original accepted candidates and source files remain available and unchanged.",
                "Rights, privacy, OCR, language, duplicates and leakage require review.",
                "No translation, source-group split, tokenizer or training was performed.",
            ],
        }
        (staging / "manifest.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(output_dir)
    print(f"ASCII-cleaned candidate: {output_dir}", flush=True)
    print(f"Totals: {dict(total)}", flush=True)
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screened_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("expected_modified", type=int)
    args = parser.parse_args()
    prepare(args.screened_dir, args.output_dir, args.expected_modified)
