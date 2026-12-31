"""Create a separate Sangraha pilot copy without unknown-token markers."""

import argparse
import collections
import copy
import hashlib
import json
import random
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from prepare_sangraha_documents import CONTROL, SCHEMA, TELUGU, preview, sha256_file


MARKER = re.compile(r"<unk>", re.IGNORECASE)
WRAPPED = re.compile(r"\(\s*(?:<unk>\s*)+\)", re.IGNORECASE)


def remove_markers(text):
    marker_count = len(MARKER.findall(text))
    without_wrapped, wrapper_count = WRAPPED.subn("", text)
    return MARKER.sub("", without_wrapped), marker_count, wrapper_count


def create_clean_copy(pilot, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    manifest_path = pilot / "manifest.json"
    original = json.loads(manifest_path.read_text(encoding="utf-8"))
    conflict_file = pilot / original["conflict_report"]["file"]
    if sha256_file(conflict_file) != original["conflict_report"]["sha256"]:
        raise ValueError(f"Conflict report checksum mismatch: {conflict_file}")
    conflicts = {
        (row["source_file"], row["source_row"]): row
        for row in (
            json.loads(line) for line in conflict_file.read_text(encoding="utf-8").splitlines()
        )
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    print(f"Writing cleaned copy to: {staging}", flush=True)
    counts = collections.Counter()
    id_hashes = collections.defaultdict(set)
    updated_conflicts = []
    samples = []
    rng = random.Random(20261224)
    files = []
    for file in original["files"]:
        source = pilot / file["output_file"]
        if sha256_file(source) != file["output_sha256"]:
            raise ValueError(f"Pilot file checksum mismatch: {source}")
        source_parquet = pq.ParquetFile(source)
        destination = staging / file["output_file"]
        file_rows = 0
        with pq.ParquetWriter(destination, SCHEMA, compression="zstd") as writer:
            for batch in source_parquet.iter_batches(batch_size=1024, columns=SCHEMA.names):
                output_rows = []
                for row in batch.to_pylist():
                    text, markers, wrappers = remove_markers(row["text"])
                    if not text.strip():
                        raise ValueError(
                            f"Document becomes empty: {row['source_file']} row {row['source_row']}"
                        )
                    counts["documents"] += 1
                    file_rows += 1
                    counts["documents_changed"] += bool(markers)
                    counts["markers_removed"] += markers
                    counts["marker_only_parentheses_removed"] += wrappers
                    counts["rows_with_replacement_character"] += "\ufffd" in text
                    counts["rows_with_control_character"] += bool(CONTROL.search(text))
                    counts["rows_without_telugu_block"] += not bool(TELUGU.search(text))
                    row["text"] = text
                    key = (row["source_file"], row["source_row"])
                    if key in conflicts:
                        conflict = dict(conflicts[key])
                        if conflict["doc_id"] != row["doc_id"]:
                            raise ValueError(f"Conflicting ID mismatch: {key}")
                        conflict["text_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
                        id_hashes[row["doc_id"]].add(conflict["text_sha256"])
                        updated_conflicts.append(conflict)
                    output_rows.append(row)
                    sample = {
                        "doc_id": row["doc_id"], "source_file": row["source_file"],
                        "source_row": row["source_row"], "text": text[:2000],
                    }
                    if len(samples) < 100:
                        samples.append(sample)
                    else:
                        index = rng.randrange(counts["documents"])
                        if index < len(samples):
                            samples[index] = sample
                if output_rows:
                    writer.write_table(pa.Table.from_pylist(output_rows, schema=SCHEMA))
        if file_rows != file["output_rows"]:
            raise RuntimeError(f"Unexpected document count: {source}")
        if sha256_file(source) != file["output_sha256"]:
            raise RuntimeError(f"Pilot file changed during processing: {source}")
        new_file = dict(file)
        new_file["output_sha256"] = sha256_file(destination)
        files.append(new_file)
        print(f"Processed {file_rows:,} documents from {source.name}", flush=True)

    if len(updated_conflicts) != len(conflicts):
        raise RuntimeError("Not all original conflicting-ID records were preserved")
    if counts["documents"] != original["counts"]["kept_rows"]:
        raise RuntimeError("Output and input document counts do not match")
    conflict_output = staging / "id-conflicts.jsonl"
    with conflict_output.open("w", encoding="utf-8", newline="\n") as stream:
        for row in updated_conflicts:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (staging / "samples.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for sample in samples:
            stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
    (staging / "preview.html").write_text(preview(samples, counts["documents"]), encoding="utf-8")

    manifest = copy.deepcopy(original)
    manifest["created_at"] = datetime.now(timezone.utc).isoformat()
    manifest["source_pilot"] = {
        "path": str(pilot),
        "manifest_sha256": sha256_file(manifest_path),
        "conflict_report_sha256": original["conflict_report"]["sha256"],
    }
    manifest["processing"].append(
        "Remove <unk> markers and parentheses containing only those markers, without dropping documents."
    )
    manifest["unknown_marker_removal"] = {
        key: counts[key]
        for key in ("documents_changed", "markers_removed", "marker_only_parentheses_removed")
    }
    for key in (
        "rows_with_replacement_character", "rows_with_control_character", "rows_without_telugu_block"
    ):
        manifest["counts"][key] = counts[key]
    manifest["conflicting_ids"] = sum(len(hashes) > 1 for hashes in id_hashes.values())
    manifest["conflict_report"] = {
        "file": conflict_output.name,
        "sha256": sha256_file(conflict_output),
        "scope": "Records whose IDs conflicted in the input pilot, including any subsequently resolved IDs.",
    }
    manifest["files"] = files
    (staging / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    staging.rename(output)
    print(f"Cleaned copy complete: {output}; {dict(manifest['unknown_marker_removal'])}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    create_clean_copy(args.pilot, args.output)


if __name__ == "__main__":
    main()
