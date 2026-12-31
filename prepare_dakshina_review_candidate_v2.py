"""Prepare a review-only Dakshina candidate excluding identified held-out matches."""

import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from prepare_indiccorpv2_candidate import sha256_file, write_json


ROOT = Path(r"E:\TeluguLLM")
SOURCE = ROOT / "03_clean" / "dakshina-train-candidate-v1" / "manifest.json"
AUDIT = ROOT / "manifests" / "dakshina-heldout-overlap-2026-12-31" / "manifest.json"
OUTPUT = ROOT / "03_clean" / "dakshina-train-candidate-v2"
KINDS = ("native_wikipedia", "transliteration_lexicon")


def review_positions(audit, audit_dir):
    positions = defaultdict(set)
    for name in ("overlap", "privacy"):
        meta = audit["outputs"][name]
        path = audit_dir / meta["file"]
        if sha256_file(path) != meta["sha256"]:
            raise ValueError(f"Audit output checksum mismatch: {path}")
        counts = Counter()
        seen = set()
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                key = (row["candidate"], row["candidate_line"])
                if key[0] not in KINDS or type(key[1]) is not int or key[1] < 1 or key in seen:
                    raise ValueError(f"Invalid or duplicate review reference: {key}")
                seen.add(key)
                counts[key[0]] += 1
                positions[key].add("heldout_exact_overlap" if name == "overlap" else "privacy_indicator")
        for kind in KINDS:
            field = "overlap_records" if name == "overlap" else "privacy_records"
            if counts[kind] != audit["candidates"][kind]["counts"][field]:
                raise ValueError(f"Audit finding count mismatch: {name}:{kind}")
    return positions


def prepare(source_manifest, audit_manifest, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    source_hash, audit_hash = sha256_file(source_manifest), sha256_file(audit_manifest)
    source = json.loads(source_manifest.read_text(encoding="utf-8"))
    audit = json.loads(audit_manifest.read_text(encoding="utf-8"))
    if (source["source_id"] != "google-dakshina" or source["split"] != "train"
            or source["training_ready"] is not False or audit["status"] != "review-only"
            or audit["training_ready"] is not False or audit["candidate_manifest_sha256"] != source_hash):
        raise ValueError("Unexpected source or audit manifest")
    if sha256_file(Path(audit["checksum_file"])) != audit["checksum_sha256"]:
        raise ValueError("Audit checksum list changed")
    positions = review_positions(audit, audit_manifest.parent)
    for info in audit["heldout"].values():
        if sha256_file(Path(info["path"])) != info["sha256"]:
            raise ValueError("Held-out audit input changed")
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    results = {}
    seen = set()
    with (stage / "review.jsonl").open("x", encoding="utf-8", newline="\n") as review:
        for kind in KINDS:
            meta = source["datasets"][kind]
            path = source_manifest.parent / meta["output"]
            if (Path(audit["candidates"][kind]["candidate_file"]) != path
                    or audit["candidates"][kind]["sha256"] != meta["output_sha256"]):
                raise ValueError(f"Audit references different candidate: {kind}")
            result_path = stage / f"{kind}.jsonl"
            digest = hashlib.sha256()
            counts = Counter({"input_records": 0, "candidate_records": 0, "review_records": 0})
            with path.open("rb") as stream, result_path.open("xb") as dest:
                for number, line in enumerate(stream, 1):
                    digest.update(line)
                    row = json.loads(line)
                    if row["source_line"] != number:
                        raise ValueError(f"Source-line mismatch: {kind}:{number}")
                    key = (kind, number)
                    counts["input_records"] += 1
                    if key in positions:
                        seen.add(key)
                        counts["review_records"] += 1
                        counts.update(positions[key])
                        review.write(json.dumps({"candidate": kind, "v1_line": number,
                                                 "reasons": sorted(positions[key])}) + "\n")
                    else:
                        dest.write(line)
                        counts["candidate_records"] += 1
            if (digest.hexdigest() != meta["output_sha256"] or sha256_file(path) != meta["output_sha256"]
                    or counts["input_records"] != meta["counts"]["records"]):
                raise ValueError(f"Input checksum or count mismatch: {path}")
            results[kind] = {"output": result_path.name, "output_sha256": sha256_file(result_path),
                             "counts": dict(counts)}
    if seen != set(positions):
        raise ValueError("Review references not found in source")
    if sha256_file(source_manifest) != source_hash or sha256_file(audit_manifest) != audit_hash:
        raise ValueError("Manifest changed during preparation")
    if sha256_file(Path(audit["checksum_file"])) != audit["checksum_sha256"]:
        raise ValueError("Audit checksum list changed during preparation")
    for info in audit["outputs"].values():
        if sha256_file(audit_manifest.parent / info["file"]) != info["sha256"]:
            raise ValueError("Audit findings changed during preparation")
    for info in audit["heldout"].values():
        if sha256_file(Path(info["path"])) != info["sha256"]:
            raise ValueError("Held-out audit input changed during preparation")
    manifest = {
        "source_id": "google-dakshina", "status": "candidate-pending-quality-and-rights-review",
        "training_ready": False, "split": "train", "license": source["license"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_manifest": str(source_manifest), "source_manifest_sha256": source_hash,
        "overlap_audit": str(audit_manifest), "overlap_audit_sha256": audit_hash,
        "datasets": results,
        "review": {"file": "review.jsonl", "sha256": sha256_file(stage / "review.jsonl"),
                   "records": len(seen)},
        "limitations": [
            "This version supersedes v1 for review; do not combine the overlapping candidates.",
            "Identified exact held-out matches and privacy indicators are held by reference; source v1 and raw data remain unchanged.",
            "Only selected held-out files and contact patterns were checked; variants, source pages and other privacy risks remain unresolved.",
            "No new split, rights approval, privacy decision or training approval is granted.",
        ],
    }
    write_json(stage / "manifest.json", manifest)
    stage.rename(output)
    return manifest


if __name__ == "__main__":
    result = prepare(SOURCE, AUDIT, OUTPUT)
    print(json.dumps({key: value["counts"] for key, value in result["datasets"].items()}))
