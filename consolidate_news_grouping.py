"""Merge overlapping repeated-field evidence into news row review groups."""

import json
from pathlib import Path

from audit_song_near_duplicates import connected_groups
from prepare_indiccorpv2_candidate import sha256_file


WORKSPACE = Path(r"E:\TeluguLLM")
INPUT = WORKSPACE / "manifests" / "news-field-grouping-2026-12-31"
OUTPUT = WORKSPACE / "manifests" / "news-row-grouping-2026-12-31.json"


def combine(groups):
    pairs = []
    for group in groups:
        rows = sorted({item["data_row"] for item in group["records"]})
        if len(rows) < 2:
            raise ValueError("Field group does not link different rows")
        pairs.extend((rows[0], row, 0, 0) for row in rows[1:])
    return connected_groups(pairs)


def audit(source_dir, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    manifest_path = source_dir / "manifest.json"
    manifest_hash = sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["status"] != "review-only" or manifest["training_ready"] is not False:
        raise ValueError("Unexpected news grouping status")
    group_path = source_dir / manifest["groups"]["file"]
    if sha256_file(group_path) != manifest["groups"]["sha256"]:
        raise ValueError("Field grouping checksum mismatch")
    with group_path.open(encoding="utf-8") as stream:
        raw_groups = [json.loads(line) for line in stream]
    if len(raw_groups) != manifest["counts"]["groups"]:
        raise ValueError("Field grouping count mismatch")
    groups = combine(raw_groups)
    if sum(map(len, groups)) != manifest["counts"]["distinct_rows_in_groups"]:
        raise ValueError("Row grouping count mismatch")
    if sha256_file(manifest_path) != manifest_hash or sha256_file(group_path) != manifest["groups"]["sha256"]:
        raise ValueError("Input changed")
    result = {
        "status": "review-only",
        "training_ready": False,
        "source_id": manifest["source_id"],
        "input_manifest": str(manifest_path),
        "input_manifest_sha256": manifest_hash,
        "field_groups_sha256": manifest["groups"]["sha256"],
        "counts": {"field_groups": len(raw_groups), "row_groups": len(groups),
                   "rows_in_groups": sum(map(len, groups))},
        "groups": groups,
        "limitations": [
            "Groups are transitive possible relationships, not confirmed duplicate articles.",
            "Short fields, near-duplicates and cross-source relationships remain unchecked.",
            "Rows outside groups are not proven unique. No split or training approval is granted.",
        ],
    }
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return result


if __name__ == "__main__":
    print(json.dumps(audit(INPUT, OUTPUT)["counts"]))
