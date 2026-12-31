"""Create a reference-only, non-training Sangraha split proposal."""

import hashlib
import json
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from prepare_indiccorpv2_candidate import sha256_file, write_json


ROOT = Path(r"E:\TeluguLLM")
SOURCE = ROOT / "03_clean" / "sangraha-synthetic-full-no-unk" / "manifest.json"
GROUPS = ROOT / "manifests" / "sangraha-grouping-review-2026-12-31"
QUALITY = ROOT / "manifests" / "sangraha-synthetic-quality-audit-2026-12-31"
PRIVACY = ROOT / "manifests" / "candidate-privacy-indicators-2026-12-31" / "sangraha"
ARC = ROOT / "manifests" / "arc-exact-overlap-2026-12-31" / "sangraha.json"
DAKSHINA = ROOT / "manifests" / "dakshina-cross-source-overlap-2026-12-31" / "sangraha"
OUTPUT = ROOT / "manifests" / "sangraha-proposed-splits-2026-12-31"
SEED = "telugullm-sangraha-2026-12-31"
CODES = {"proposed_train": 0, "proposed_validation": 1, "proposed_test": 2, "held_for_review": 3}


def assignment(anchor, seed=SEED):
    data = json.dumps([seed, anchor[0], anchor[1]], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    bucket = int.from_bytes(hashlib.sha256(data).digest()[:8], "big") % 10000
    return 0 if bucket < 9000 else 1 if bucket < 9500 else 2


def load_inputs(source_path, groups_dir, quality_dir, privacy_dir, arc_path, dak_dir):
    source_hash = sha256_file(source_path)
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if source["source_id"] != "ai4bharat-sangraha-synthetic-telugu" or source["training_ready"] is not False:
        raise ValueError("Unexpected candidate")
    files = source["files"]
    shard_order = {}
    for i, item in enumerate(files):
        name, count = item["output_file"], item["output_rows"]
        if Path(name).name != name or name in shard_order or type(count) is not int or count < 1:
            raise ValueError("Invalid candidate shard metadata")
        shard_order[name] = i
    total = sum(item["output_rows"] for item in files)
    if total != source["counts"]["kept_rows"]:
        raise ValueError("Candidate count mismatch")
    report_paths = {
        "grouping": groups_dir / "manifest.json", "grouping_validation": groups_dir / "validation.json",
        "quality": quality_dir / "manifest.json", "privacy": privacy_dir / "manifest.json",
        "arc": arc_path, "dakshina": dak_dir / "manifest.json",
    }
    inputs = {name: {"path": str(path), "sha256": sha256_file(path)} for name, path in report_paths.items()}
    reports = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in report_paths.items()}
    for name in ("grouping", "quality", "privacy", "arc", "dakshina"):
        report = reports[name]
        if report["training_ready"] is not False or report["candidate_manifest_sha256"] != source_hash:
            raise ValueError(f"Incompatible evidence: {name}")
        if report["counts"]["records"] != total:
            raise ValueError(f"Evidence coverage mismatch: {name}")
    if (reports["grouping_validation"]["status"] != "verified-review-constraints-only"
            or reports["grouping_validation"]["grouping_manifest_sha256"] != inputs["grouping"]["sha256"]):
        raise ValueError("Grouping validation is incompatible")
    if (reports["arc"]["counts"]["matching_fields"] != 0
            or reports["dakshina"]["counts"]["matching_records"] != 0):
        raise ValueError("Held-out matches require a separate hold index")

    def checked_file(kind, path, expected):
        if sha256_file(path) != expected:
            raise ValueError(f"Evidence checksum mismatch: {path}")
        inputs[kind] = {"path": str(path), "sha256": expected}
        return path

    grouping = reports["grouping"]
    components_path = checked_file("components", groups_dir / grouping["outputs"]["components.jsonl"]["file"],
                                   grouping["outputs"]["components.jsonl"]["sha256"])
    quality = reports["quality"]
    quality_path = checked_file("quality_findings", quality_dir / quality["findings"]["file"],
                                quality["findings"]["sha256"])
    privacy = reports["privacy"]
    privacy_path = checked_file("privacy_findings", privacy_dir / privacy["findings"]["file"],
                                privacy["findings"]["sha256"])

    def check_ref(name, number):
        if name not in shard_order or type(number) is not int or not 1 <= number <= files[shard_order[name]]["output_rows"]:
            raise ValueError("Invalid candidate reference")
        return name, number

    direct_holds = set()
    for kind, path in (("quality", quality_path), ("privacy", privacy_path)):
        seen = set()
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if kind == "quality":
                    ref = check_ref(row["candidate_shard"], row["candidate_row"] + 1)
                    if not row["flags"]:
                        raise ValueError("Empty quality finding")
                else:
                    file = Path(row["candidate_file"])
                    if file.parent != source_path.parent or not row["fields"]:
                        raise ValueError("Invalid privacy reference")
                    ref = check_ref(file.name, row["record_number"])
                if ref in seen:
                    raise ValueError("Duplicate finding reference")
                seen.add(ref)
        expected = reports[kind]["counts"]["records_with_findings" if kind == "quality" else "records_with_indicators"]
        if len(seen) != expected:
            raise ValueError(f"Finding count mismatch: {kind}")
        direct_holds.update(seen)

    groups, members = [], {}
    with components_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            refs = [check_ref(ref["shard"], ref["row"]) for ref in row["records"]]
            if len(refs) < 2 or len(set(refs)) != len(refs) or any(ref in members for ref in refs):
                raise ValueError("Invalid or overlapping components")
            anchor = min(refs, key=lambda ref: (shard_order[ref[0]], ref[1]))
            hold = any(ref in direct_holds for ref in refs)
            code = CODES["held_for_review"] if hold else assignment(anchor)
            for ref in refs:
                members[ref] = code
            groups.append(refs)
    expected = grouping["counts"]
    if len(groups) != expected["components"] or len(members) != expected["records_in_components"]:
        raise ValueError("Component count mismatch")
    return source, source_hash, inputs, direct_holds, members, groups


def propose(source_path, groups_dir, quality_dir, privacy_dir, arc_path, dak_dir, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    source, source_hash, inputs, holds, members, _ = load_inputs(
        source_path, groups_dir, quality_dir, privacy_dir, arc_path, dak_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    totals = Counter({name: 0 for name in CODES})
    outputs = []
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as temp:
        stage = Path(temp)
        for item in source["files"]:
            name, count = item["output_file"], item["output_rows"]
            path = source_path.parent / name
            if sha256_file(path) != item["output_sha256"]:
                raise ValueError(f"Candidate checksum mismatch: {path}")
            codes = bytearray(count)
            for i in range(count):
                ref = (name, i + 1)
                if ref in members:
                    code = members[ref]
                elif ref in holds:
                    code = CODES["held_for_review"]
                else:
                    code = assignment(ref)
                codes[i] = code
            for split, code in CODES.items():
                totals[split] += codes.count(code)
            file = name + ".assignments.parquet"
            pq.write_table(pa.table({"assignment": pa.array(codes, type=pa.uint8())}), stage / file, compression="zstd")
            if sha256_file(path) != item["output_sha256"]:
                raise ValueError(f"Candidate changed: {path}")
            outputs.append({"candidate_shard": name, "candidate_sha256": item["output_sha256"],
                            "rows": count, "file": file, "sha256": sha256_file(stage / file)})
            print(f"proposal: {len(outputs)}/{len(source['files'])} shards", flush=True)
        if sum(totals.values()) != source["counts"]["kept_rows"]:
            raise ValueError("Assignment count mismatch")
        for info in inputs.values():
            if sha256_file(Path(info["path"])) != info["sha256"]:
                raise ValueError(f"Evidence changed: {info['path']}")
        if sha256_file(source_path) != source_hash:
            raise ValueError("Candidate manifest changed")
        report = {
            "status": "proposed-reference-assignments-only", "training_ready": False,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "candidate_manifest": str(source_path), "candidate_manifest_sha256": source_hash,
            "inputs": inputs, "seed": SEED, "codes": CODES, "counts": dict(totals),
            "directly_flagged_records": len(holds), "outputs": outputs,
            "reference_format": "Each assignment Parquet row corresponds to the same one-based row of its candidate shard; it contains no source text.",
            "method": "Hash the seed and canonical candidate reference into 90/5/5 buckets; components share an anchor. Hold all directly flagged records and their entire components.",
            "limitations": [
                "Provisional references only; no record, including an unflagged record, is approved for training.",
                "Held flags and group propagation are not deletion or final quality decisions.",
                "Near duplicates, other sources, privacy, rights and source-work provenance remain unresolved.",
                "Selected held-out exact checks do not prove absence of benchmark or cross-split leakage.",
                "No actual data was placed into 04_splits.",
            ],
        }
        write_json(stage / "manifest.json", report)
        stage.rename(output)
    return report


if __name__ == "__main__":
    print(json.dumps(propose(SOURCE, GROUPS, QUALITY, PRIVACY, ARC, DAKSHINA, OUTPUT)["counts"]))
