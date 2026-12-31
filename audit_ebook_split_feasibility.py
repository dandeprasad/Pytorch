"""Measure book-level split feasibility without assigning or copying text."""

import hashlib
import itertools
import json
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from prepare_indiccorpv2_candidate import sha256_file, write_json


ROOT = Path(r"E:\TeluguLLM")
SOURCES = {
    "gutenberg": ("gutenberg-ebooks-candidate-v1", "book_id"),
    "wikisource": ("wikisource-ebooks-candidate-v1", "page_id"),
    "internet-archive": ("internet-archive-ocr-candidate-v1", "identifier"),
}
OUTPUT = ROOT / "04_splits" / "review-only" / "ebook-split-feasibility-2026-12-31"


def best_small_partition(sizes):
    if not 3 <= len(sizes) <= 10:
        return None
    total = sum(sizes)
    if not total:
        return None
    best = None
    for parts in itertools.product(range(3), repeat=len(sizes)):
        if len(set(parts)) != 3:
            continue
        counts = [0, 0, 0]
        for size, part in zip(sizes, parts):
            counts[part] += size
        error = max(abs(count / total - target) for count, target in zip(counts, (0.9, 0.05, 0.05)))
        if best is None or error < best[0]:
            best = (error, counts)
    if best is None:
        return None
    return {"minimum_maximum_deviation_percentage_points": 100 * best[0],
            "counts_for_one_best_partition": best[1], "target_percentages": [90, 5, 5]}


def inspect(source_path, holds_dir, group_key):
    manifest_hash = sha256_file(source_path)
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if source["training_ready"] is not False:
        raise ValueError("Unexpected candidate status")
    holds_path = holds_dir / "manifest.json"
    holds_hash = sha256_file(holds_path)
    holds = json.loads(holds_path.read_text(encoding="utf-8"))
    if holds["training_ready"] is not False or holds["candidate_manifest_sha256"] != manifest_hash:
        raise ValueError("Incompatible hold index")
    review_file = holds_dir / holds["review"]["file"]
    if sha256_file(review_file) != holds["review"]["sha256"]:
        raise ValueError("Hold index checksum mismatch")
    held = set()
    with review_file.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            path = Path(row["candidate_file"])
            number = row["record_number"]
            if (path.parent != source_path.parent or path.name not in ("passages.jsonl", "review.jsonl")
                    or type(number) is not int or number < 1 or not row["reasons"]
                    or (path.name, number) in held):
                raise ValueError("Invalid hold reference")
            held.add((path.name, number))
    if len(held) != holds["counts"]["held_records"]:
        raise ValueError("Hold count mismatch")
    groups = defaultdict(Counter)
    seen = set()
    for filename, count_key in (("passages.jsonl", "kept_rows"), ("review.jsonl", "review_rows")):
        path = source_path.parent / filename
        expected = source["outputs"][filename]["sha256"]
        digest, count = hashlib.sha256(), 0
        with path.open("rb") as stream:
            for count, line in enumerate(stream, 1):
                digest.update(line)
                row = json.loads(line)
                group = row[group_key]
                if not isinstance(group, str) or not group.strip() or not isinstance(row["quality_flags"], list):
                    raise ValueError(f"Invalid book metadata: {filename}:{count}")
                ref = (filename, count)
                if ref in held:
                    seen.add(ref)
                flagged = filename == "review.jsonl" or ref in held or bool(row["quality_flags"])
                groups[group]["held" if flagged else "available_for_proposal"] += 1
        if count != source["counts"][count_key] or digest.hexdigest() != expected or sha256_file(path) != expected:
            raise ValueError(f"Candidate count or checksum mismatch: {path}")
    if seen != held:
        raise ValueError("Some hold references were not found")
    if (sha256_file(source_path) != manifest_hash or sha256_file(holds_path) != holds_hash
            or sha256_file(review_file) != holds["review"]["sha256"]):
        raise ValueError("Evidence changed during inspection")
    sizes = [group["available_for_proposal"] for group in groups.values() if group["available_for_proposal"]]
    return {
        "candidate_manifest": str(source_path), "candidate_manifest_sha256": manifest_hash,
        "hold_manifest": str(holds_path), "hold_manifest_sha256": holds_hash,
        "candidate_records": sum(sum(group.values()) for group in groups.values()),
        "book_or_item_groups": len(groups), "groups_with_unheld_records": len(sizes),
        "directly_held_records": sum(group["held"] for group in groups.values()),
        "unheld_records": sum(sizes), "largest_unheld_group": max(sizes, default=0),
        "unheld_group_sizes_descending": sorted(sizes, reverse=True),
        "best_90_5_5_if_at_most_ten_groups": best_small_partition(sizes),
    }


def audit(workspace, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, (directory, field) in SOURCES.items():
        results[name] = inspect(workspace / "03_clean" / directory / "manifest.json",
                                workspace / "manifests" / "candidate-review-holds-2026-12-31" / name, field)
        print(f"book grouping checked: {name}", flush=True)
    report = {
        "status": "review-only-feasibility", "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "sources": results,
        "method": "Count unheld and held candidate rows per recorded book/item identifier; optimize 90/5/5 only when at most ten groups.",
        "limitations": [
            "No split assignments or source text are produced. Direct review holds are excluded from the feasibility calculation.",
            "Different identifiers may be editions of the same work, including across sources; such links remain unchecked.",
            "Book-level quality, copyright, privacy and cross-source leakage are not cleared.",
            "A feasible ratio is not permission to split or train.",
        ],
    }
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as temp:
        stage = Path(temp)
        write_json(stage / "manifest.json", report)
        stage.rename(output)
    return report


if __name__ == "__main__":
    print(json.dumps(audit(ROOT, OUTPUT)["sources"]))
