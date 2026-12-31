"""Select reproducible review references from existing clean candidates."""

import bisect
import json
import random
from datetime import datetime, timezone
from pathlib import Path

from prepare_indiccorpv2_candidate import sha256_file, write_json


WORKSPACE = Path(r"E:\TeluguLLM")
OUTPUT = WORKSPACE / "manifests" / "clean-candidate-review-samples-2026-12-31.json"
SEED = "2026-12-31-clean-candidate-v1"


def sample_chunks(chunks, limit, seed):
    ends = []
    total = 0
    for chunk in chunks:
        if chunk["records"] < 0:
            raise ValueError("Negative chunk size")
        if not Path(chunk["file"]).is_file():
            raise FileNotFoundError(chunk["file"])
        total += chunk["records"]
        ends.append(total)
    positions = sorted(random.Random(seed).sample(range(total), min(limit, total)))
    result = []
    for position in positions:
        index = bisect.bisect_right(ends, position)
        previous = ends[index - 1] if index else 0
        chunk = chunks[index]
        result.append({
            "file": chunk["file"],
            "expected_sha256": chunk["sha256"],
            "record_number": position - previous + 1,
            "format": chunk["format"],
        })
    return result


def chunk(path, sha256, records, format):
    return {"file": str(path), "sha256": sha256, "records": records, "format": format}


def load_manifest(root, name):
    path = root / name / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["training_ready"] is not False:
        raise ValueError(f"Unexpected readiness: {path}")
    return path, manifest


def build(workspace=WORKSPACE, output=OUTPUT):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    root = workspace / "03_clean"
    sources = {}

    def add(source, manifest_path, all_chunks, flagged_chunks=None):
        count = sum(item["records"] for item in all_chunks)
        result = {
            "candidate_manifest": str(manifest_path),
            "candidate_manifest_sha256": sha256_file(manifest_path),
            "records_in_sampling_frame": count,
            "sample": sample_chunks(all_chunks, 100, f"{SEED}:{source}:all"),
        }
        if flagged_chunks is None:
            result["flagged_sample_status"] = "not indexed; review remains pending"
        else:
            result["flagged_records_in_sampling_frame"] = sum(x["records"] for x in flagged_chunks)
            result["flagged_sample"] = sample_chunks(flagged_chunks, 20, f"{SEED}:{source}:flagged")
        sources[source] = result

    manifest_path, manifest = load_manifest(root, "indiccorpv2-candidate-v1")
    candidate = manifest_path.parent
    add("indiccorpv2", manifest_path,
        [chunk(Path(x["input"]), x["input_sha256"], x["counts"]["input_rows"], "extracted-text-line")
         for x in manifest["shards"]],
        [chunk(candidate / x["review"], x["review_sha256"], x["counts"].get("review_rows", 0), "review-jsonl")
         for x in manifest["shards"]])

    manifest_path, manifest = load_manifest(root, "samanantar-parallel-candidate-v1")
    add("samanantar", manifest_path,
        [chunk(manifest_path.parent / x["output"], x["output_sha256"], x["records"], "candidate-jsonl")
         for x in manifest["shards"]])

    manifest_path, manifest = load_manifest(root, "sangraha-synthetic-full-no-unk")
    audit = workspace / "manifests" / "sangraha-synthetic-quality-audit-2026-12-31"
    audit_manifest = json.loads((audit / "manifest.json").read_text(encoding="utf-8"))
    if audit_manifest["candidate_manifest_sha256"] != sha256_file(manifest_path):
        raise ValueError("Sangraha audit does not match candidate manifest")
    add("sangraha", manifest_path,
        [chunk(manifest_path.parent / x["output_file"], x["output_sha256"], x["output_rows"], "parquet-row")
         for x in manifest["files"]],
        [chunk(audit / audit_manifest["findings"]["file"], audit_manifest["findings"]["sha256"],
               audit_manifest["counts"]["records_with_findings"], "audit-findings-jsonl")])

    manifest_path, manifest = load_manifest(root, "dakshina-train-candidate-v1")
    for kind, data in manifest["datasets"].items():
        add(f"dakshina-{kind}", manifest_path,
            [chunk(manifest_path.parent / data["output"], data["output_sha256"],
                   data["counts"]["records"], "candidate-jsonl")])

    for name in ("wikisource-ebooks-candidate-v1", "internet-archive-ocr-candidate-v1",
                 "gutenberg-ebooks-candidate-v1"):
        manifest_path, manifest = load_manifest(root, name)
        kept = chunk(manifest_path.parent / "passages.jsonl", manifest["outputs"]["passages.jsonl"]["sha256"],
                     manifest["counts"]["kept_rows"], "candidate-jsonl")
        review = chunk(manifest_path.parent / "review.jsonl", manifest["outputs"]["review.jsonl"]["sha256"],
                       manifest["counts"]["review_rows"], "review-jsonl")
        add(name, manifest_path, [kept, review], [review])

    manifest_path, manifest = load_manifest(root, "telugu-history-pilot")
    add("telugu-history-pilot-only", manifest_path,
        [chunk(manifest_path.parent / manifest["output_file"], manifest["output_sha256"],
               manifest["counts"]["retained_rows"], "parquet-row")])

    report = {
        "status": "review-samples-only",
        "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sampling": {
            "method": "Uniform sampling without replacement from manifest-declared record ranges",
            "seed": SEED,
            "record_limit": 100,
            "flagged_limit": 20,
            "numbering": "One-based record number within each named file, including for Parquet rows.",
            "human_review_complete": False,
        },
        "sources": sources,
        "limitations": [
            "These are pointers only; no source text was copied or manually reviewed.",
            "Counts and hashes are taken from existing manifests; referenced data files were not rehashed in this sampling step.",
            "Some candidates cover only part of a source; other extracted sources are not covered by this sample index.",
            "No rights, privacy, quality, duplicate, split or training approval is implied.",
        ],
    }
    write_json(output, report)
    return report


if __name__ == "__main__":
    result = build()
    print(f"Prepared samples for {len(result['sources'])} candidate sources")
