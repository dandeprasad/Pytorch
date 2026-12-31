"""Audit Sangraha candidate records without copying text or approving training."""

import json
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

from prepare_indiccorpv2_candidate import quality_flags, sha256_file, write_json


WORKSPACE = Path(r"E:\TeluguLLM")
SOURCE = WORKSPACE / "03_clean" / "sangraha-synthetic-full-no-unk"
OUTPUT = WORKSPACE / "manifests" / "sangraha-synthetic-quality-audit-2026-12-31"


def audit(source_dir, output_dir):
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_dir}")
    manifest_path = source_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["source_id"] != "ai4bharat-sangraha-synthetic-telugu" or manifest["training_ready"] is not False:
        raise ValueError("Unexpected source or readiness status")
    conflict_file = source_dir / manifest["conflict_report"]["file"]
    if sha256_file(conflict_file) != manifest["conflict_report"]["sha256"]:
        raise ValueError("Conflict report checksum mismatch")
    conflicts = set()
    with conflict_file.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["source_file"], row["source_row"])
            if key in conflicts:
                raise ValueError(f"Duplicate conflict source position: {key}")
            conflicts.add(key)
    stage = Path(tempfile.mkdtemp(prefix=output_dir.name + ".building-", dir=output_dir.parent))
    print(f"Writing audit to {stage}", flush=True)
    totals = Counter()
    files = []
    seen_conflicts = set()
    progress = {"status": "in_progress", "completed_shards": files}
    write_json(stage / "progress.json", progress)
    findings_path = stage / "findings.jsonl"
    with findings_path.open("x", encoding="utf-8", newline="\n") as findings:
        for item in manifest["files"]:
            name = item["output_file"]
            if Path(name).name != name:
                raise ValueError(f"Unsafe candidate shard name: {name}")
            shard = source_dir / name
            expected_hash = item["output_sha256"]
            if sha256_file(shard) != expected_hash:
                raise ValueError(f"Candidate checksum mismatch: {shard}")
            parquet = pq.ParquetFile(shard)
            required = {"doc_id", "text", "source_file", "source_row"}
            if not required.issubset(parquet.schema_arrow.names):
                raise ValueError(f"Missing candidate columns: {shard}")
            counts = Counter()
            for batch in parquet.iter_batches(batch_size=2048, columns=sorted(required)):
                for row in batch.to_pylist():
                    if not isinstance(row["doc_id"], str) or not isinstance(row["text"], str) \
                            or not isinstance(row["source_file"], str) or type(row["source_row"]) is not int:
                        raise ValueError(f"Invalid candidate row: {shard}:{counts['records'] + 1}")
                    flags = quality_flags(row["text"].encode("utf-8"))
                    key = (row["source_file"], row["source_row"])
                    if key in conflicts:
                        flags.append("conflicting_source_id")
                        seen_conflicts.add(key)
                    if flags:
                        findings.write(json.dumps({
                            "candidate_shard": name, "candidate_row": counts["records"],
                            "doc_id": row["doc_id"], "source_file": row["source_file"],
                            "source_row": row["source_row"], "flags": flags,
                        }, ensure_ascii=False) + "\n")
                        counts["records_with_findings"] += 1
                        counts.update(flags)
                    counts["records"] += 1
            if counts["records"] != item["output_rows"] or sha256_file(shard) != expected_hash:
                raise ValueError(f"Candidate changed or row count differs: {shard}")
            files.append({"file": str(shard), "sha256": expected_hash, "counts": dict(counts)})
            totals.update(counts)
            write_json(stage / "progress.json", progress)
            print(f"{name}: {counts['records']:,} records; {counts['records_with_findings']:,} findings", flush=True)
    expected = manifest["counts"]
    if totals["records"] != expected["kept_rows"]:
        raise ValueError("Candidate total differs from its manifest")
    for audit_flag, old_flag in (
        ("without_telugu_block", "rows_without_telugu_block"),
        ("replacement_character", "rows_with_replacement_character"),
        ("control_character", "rows_with_control_character"),
    ):
        if totals[audit_flag] != expected[old_flag]:
            raise ValueError(f"Quality count changed for {audit_flag}")
    if len(seen_conflicts) != len(conflicts):
        raise ValueError("Conflict report references missing candidate records")
    result = {
        "status": "review-only",
        "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_manifest": str(manifest_path),
        "candidate_manifest_sha256": sha256_file(manifest_path),
        "conflict_report": str(conflict_file),
        "conflict_report_sha256": manifest["conflict_report"]["sha256"],
        "counts": dict(totals), "shards": files,
        "findings": {"file": findings_path.name, "sha256": sha256_file(findings_path)},
        "processing": [
            "Verify each candidate shard and conflict-report checksum.",
            "Record source positions for character-check findings and reported conflicting IDs.",
            "Do not copy text, modify the candidate or automatically discard records.",
        ],
        "limitations": [
            "Character checks are not language, quality, privacy or copyright validation.",
            "Reported conflicts may include IDs whose text became identical after marker removal.",
            "Source and derivative rights, attribution, deduplication and leakage require review.",
            "The existing candidate remains not training-ready.",
        ],
    }
    write_json(stage / "manifest.json", result)
    progress["status"] = "complete"
    write_json(stage / "progress.json", progress)
    stage.rename(output_dir)
    return result


if __name__ == "__main__":
    result = audit(SOURCE, OUTPUT)
    print(json.dumps(result["counts"]), flush=True)
