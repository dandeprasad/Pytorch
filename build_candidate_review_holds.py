"""Combine privacy and held-out findings into candidate review references."""

import json
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from audit_arc_exact_overlap import source_chunks
from prepare_indiccorpv2_candidate import sha256_file, write_json


ROOT = Path(r"E:\TeluguLLM")
PRIVACY = ROOT / "manifests" / "candidate-privacy-indicators-2026-12-31"
OVERLAP = ROOT / "manifests" / "dakshina-cross-source-overlap-2026-12-31"
OUTPUT = ROOT / "manifests" / "candidate-review-holds-2026-12-31"
SOURCES = ("gutenberg", "wikisource", "internet-archive", "samanantar", "indiccorpv2")


def collect(source, chunks, privacy_dir, overlap_dir, manifest_hash):
    allowed = {str(c["path"]): c["records"] for c in chunks}
    if len(allowed) != len(chunks):
        raise ValueError("Duplicate candidate file")
    positions = defaultdict(set)
    reports = {}
    for reason, directory, entry, count_field in (
        ("privacy_indicator", privacy_dir, "findings", "records_with_indicators"),
        ("dakshina_heldout_exact_overlap", overlap_dir, "matches", "matching_records"),
    ):
        report_path = directory / "manifest.json"
        report_hash = sha256_file(report_path)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if (report["status"] != "review-only" or report["training_ready"] is not False
                or report["source"] != source or report["candidate_manifest_sha256"] != manifest_hash):
            raise ValueError(f"Incompatible source report: {report_path}")
        file_meta = report[entry]
        findings_path = directory / file_meta["file"]
        if sha256_file(findings_path) != file_meta["sha256"]:
            raise ValueError(f"Findings checksum mismatch: {findings_path}")
        seen = set()
        with findings_path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                key = (row["candidate_file"], row["record_number"])
                if (key in seen or key[0] not in allowed or type(key[1]) is not int
                        or not 1 <= key[1] <= allowed[key[0]]):
                    raise ValueError(f"Invalid or duplicate candidate reference: {key}")
                seen.add(key)
                positions[key].add(reason)
        if len(seen) != report["counts"][count_field]:
            raise ValueError(f"Report count mismatch: {report_path}")
        if sha256_file(findings_path) != file_meta["sha256"] or sha256_file(report_path) != report_hash:
            raise ValueError("Report changed during reading")
        reports[reason] = {"manifest": str(report_path), "sha256": report_hash,
                           "findings": str(findings_path), "findings_sha256": file_meta["sha256"]}
    return positions, reports


def build(workspace, source, privacy_root, overlap_root, output):
    if source not in SOURCES:
        raise ValueError(f"Unsupported source: {source}")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    manifest_path, chunks = source_chunks(workspace, source)
    manifest_hash = sha256_file(manifest_path)
    positions, reports = collect(source, chunks, privacy_root / source, overlap_root / source, manifest_hash)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    counts = Counter({"held_records": 0, "privacy_indicator": 0, "dakshina_heldout_exact_overlap": 0,
                      "both_reasons": 0})
    with (stage / "review.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for (path, number), reasons in sorted(positions.items()):
            counts["held_records"] += 1
            counts.update(reasons)
            counts["both_reasons"] += len(reasons) > 1
            stream.write(json.dumps({"candidate_file": path, "record_number": number,
                                     "reasons": sorted(reasons)}) + "\n")
    if sha256_file(manifest_path) != manifest_hash:
        raise ValueError("Candidate manifest changed")
    for info in reports.values():
        if sha256_file(Path(info["manifest"])) != info["sha256"] or sha256_file(Path(info["findings"])) != info["findings_sha256"]:
            raise ValueError("Audit report changed during index construction")
    report = {
        "status": "review-only", "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source, "candidate_manifest": str(manifest_path),
        "candidate_manifest_sha256": manifest_hash,
        "audit_reports": reports, "counts": dict(counts),
        "review": {"file": "review.jsonl", "sha256": sha256_file(stage / "review.jsonl")},
        "limitations": [
            "This is a reference index only. Candidate data is not filtered or changed automatically.",
            "Privacy indicators can be false positives; held-out matches do not cover paraphrases or substrings.",
            "Records outside this index are not approved or proven safe, unique, or leakage-free.",
            "Candidate files must be reverified against their manifest and this index explicitly applied by any later consumer.",
        ],
    }
    write_json(stage / "manifest.json", report)
    stage.rename(output)
    return report


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in SOURCES:
        raise SystemExit(f"Usage: python build_candidate_review_holds.py <{'|'.join(SOURCES)}>")
    print(json.dumps(build(ROOT, sys.argv[1], PRIVACY, OVERLAP, OUTPUT / sys.argv[1])["counts"]))
