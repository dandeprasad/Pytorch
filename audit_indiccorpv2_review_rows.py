"""Audit quality-held IndicCorp rows without copying their text."""

import hashlib
import json
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from audit_arc_exact_overlap import load_benchmark, normalize
from audit_dakshina_heldout_overlap import CHECKSUMS, RAW, checksums, load_heldout
from audit_privacy_indicators import indicators
from prepare_indiccorpv2_candidate import quality_flags, sha256_file, write_json


ROOT = Path(r"E:\TeluguLLM")
SOURCE = ROOT / "03_clean" / "indiccorpv2-candidate-v1" / "manifest.json"
OUTPUT = ROOT / "manifests" / "indiccorpv2-review-row-audit-2026-12-31"


def scan_shard(meta, candidate_dir, native, arc, findings):
    source = Path(meta["input"])
    sidecar = candidate_dir / meta["review"]
    if sha256_file(sidecar) != meta["review_sha256"]:
        raise ValueError(f"Review sidecar checksum mismatch: {sidecar}")
    flagged = {}
    with sidecar.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            number = row["source_line"]
            if (type(number) is not int or not 1 <= number <= meta["counts"]["input_rows"]
                    or number in flagged or not row["flags"]):
                raise ValueError(f"Invalid review reference: {sidecar}")
            flagged[number] = row["flags"]
    if len(flagged) != meta["counts"].get("review_rows", 0):
        raise ValueError(f"Review count mismatch: {sidecar}")
    counts = Counter({"input_rows": 0, "review_rows": 0, "unscannable_invalid_utf8": 0,
                      "privacy_records": 0, "dakshina_exact_records": 0, "arc_exact_records": 0})
    digest = hashlib.sha256()
    seen = set()
    with source.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            digest.update(line)
            counts["input_rows"] += 1
            if number not in flagged:
                continue
            seen.add(number)
            counts["review_rows"] += 1
            if quality_flags(line) != flagged[number]:
                raise ValueError(f"Review flags disagree with source: {source}:{number}")
            try:
                text = line.decode("utf-8")
            except UnicodeDecodeError:
                counts["unscannable_invalid_utf8"] += 1
                findings.write(json.dumps({"source_file": str(source), "source_line": number,
                                           "unscannable_invalid_utf8": True}) + "\n")
                continue
            privacy = indicators(text)
            dakshina = native.get(normalize(text), [])
            arc_ids = arc.get(normalize(text), [])
            if privacy:
                counts["privacy_records"] += 1
                counts.update(privacy)
            if dakshina:
                counts["dakshina_exact_records"] += 1
            if arc_ids:
                counts["arc_exact_records"] += 1
            if privacy or dakshina or arc_ids:
                findings.write(json.dumps({"source_file": str(source), "source_line": number,
                                           "privacy_flags": privacy, "dakshina_matches": dakshina,
                                           "arc_ids": arc_ids}) + "\n")
    if (digest.hexdigest() != meta["input_sha256"] or sha256_file(source) != meta["input_sha256"]
            or sha256_file(sidecar) != meta["review_sha256"]
            or counts["input_rows"] != meta["counts"]["input_rows"] or seen != set(flagged)):
        raise ValueError(f"Source or review stability/count mismatch: {source}")
    return counts


def audit(workspace, source_manifest, raw, checksums_path, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    manifest_hash, checksum_hash = sha256_file(source_manifest), sha256_file(checksums_path)
    m = json.loads(source_manifest.read_text(encoding="utf-8"))
    if m["source_id"] != "ai4bharat-indiccorpv2" or m["training_ready"] is not False:
        raise ValueError("Unexpected IndicCorp candidate status")
    native, _, _, heldout = load_heldout(raw, checksums(checksums_path))
    arc, benchmark = load_benchmark(workspace)
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    totals = Counter()
    with (stage / "findings.jsonl").open("x", encoding="utf-8", newline="\n") as findings:
        for index, meta in enumerate(m["shards"], 1):
            totals.update(scan_shard(meta, source_manifest.parent, native, arc, findings))
            print(f"review: {index}/{len(m['shards'])} shards, {totals['review_rows']:,} held rows", flush=True)
    if totals["review_rows"] != m["counts"]["review_rows"] or totals["input_rows"] != m["counts"]["input_rows"]:
        raise ValueError("Manifest total mismatch")
    if sha256_file(source_manifest) != manifest_hash or sha256_file(checksums_path) != checksum_hash:
        raise ValueError("Candidate manifest or checksum file changed")
    for info in heldout.values():
        if sha256_file(Path(info["path"])) != info["sha256"]:
            raise ValueError("Held-out input changed")
    if sha256_file(Path(benchmark["raw"])) != benchmark["raw_sha256"] or sha256_file(Path(benchmark["derived"])) != benchmark["derived_sha256"]:
        raise ValueError("ARC input changed")
    report = {
        "status": "review-only", "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_manifest": str(source_manifest), "candidate_manifest_sha256": manifest_hash,
        "heldout": heldout, "checksum_file": str(checksums_path), "checksum_sha256": checksum_hash,
        "arc_benchmark": benchmark, "counts": dict(totals),
        "findings": {"file": "findings.jsonl", "sha256": sha256_file(stage / "findings.jsonl")},
        "limitations": [
            "Only existing quality-held extracted rows were checked; they remain held.",
            "Invalid UTF-8 rows are explicitly reported as unscannable, not treated as clear.",
            "Privacy checks detect only ASCII-style email and selected Indian mobile formats and can have false positives.",
            "Leakage checks use selected Dakshina native sentences and ARC stems with exact full-field normalization only.",
            "The local Wikipedia validation file lacks a historical checksum; its hash is not verified provenance.",
            "No records are altered or approved, and no content is copied to this report.",
        ],
    }
    write_json(stage / "manifest.json", report)
    stage.rename(output)
    return report


if __name__ == "__main__":
    print(json.dumps(audit(ROOT, SOURCE, RAW, CHECKSUMS, OUTPUT)["counts"]))
