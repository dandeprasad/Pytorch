"""Combine song relationship evidence into conservative review groups."""

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from audit_song_near_duplicates import connected_groups
from prepare_indiccorpv2_candidate import sha256_file


WORKSPACE = Path(r"E:\TeluguLLM")
MANIFESTS = WORKSPACE / "manifests"
INPUTS = {
    "exact": MANIFESTS / "song-quality-audit-2026-12-31.json",
    "title": MANIFESTS / "song-title-grouping-audit-2026-12-31.json",
    "near": MANIFESTS / "song-near-duplicate-audit-2026-12-31.json",
}
OUTPUT = MANIFESTS / "song-grouping-review-2026-12-31.json"


def combine(exact, title, near, valid_references):
    indices = {}
    references = []
    pairs = []
    kinds = Counter()

    def index(ref):
        key = (ref["collection"], ref["extracted_line"], ref["source_id"])
        if key not in valid_references:
            raise ValueError(f"Unknown song reference: {key}")
        if key not in indices:
            indices[key] = len(references)
            references.append(dict(ref))
        return indices[key]

    def edge(left, right, kind):
        a, b = index(left), index(right)
        if a == b:
            raise ValueError("Self relationship")
        pairs.append((a, b, 0, 0))
        kinds[kind] += 1

    for kind, groups in (("exact_normalized_text", exact["possible_exact_duplicate_groups"]),
                         ("same_normalized_title", title["matching_title_groups"])):
        for group in groups:
            refs = group["records"]
            if len(refs) < 2:
                raise ValueError("Relationship group has fewer than two records")
            for other in refs[1:]:
                edge(refs[0], other, kind)
    for match in near["pairs"]:
        edge(match["left"], match["right"], "near_text")
    groups = connected_groups(pairs)
    return {
        "relationship_edge_counts": dict(kinds),
        "groups": [[references[i] for i in group] for group in groups],
        "records_in_groups": sum(len(group) for group in groups),
    }


def audit(inputs, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    hashes = {key: sha256_file(path) for key, path in inputs.items()}
    reports = {key: json.loads(path.read_text(encoding="utf-8")) for key, path in inputs.items()}
    if any(report["status"] != "review-only" or report["training_ready"] is not False
           for report in reports.values()):
        raise ValueError("Unexpected report status")
    references = set()
    for name in ("wikisource", "annamayya"):
        meta = reports["exact"]["collections"][name]
        path = Path(meta["input"])
        expected = meta["input_sha256"]
        if (reports["title"]["collections"][name]["input_sha256"] != expected
                or reports["near"]["sources"][name]["sha256"] != expected
                or sha256_file(path) != expected):
            raise ValueError(f"Inconsistent source hashes: {name}")
        count = 0
        with path.open(encoding="utf-8") as stream:
            for count, line in enumerate(stream, 1):
                row = json.loads(line)
                identity = str(row["page_id"] if name == "wikisource" else row["source_row_id"])
                references.add((name, count, identity))
        if count != meta["counts"]["records"] or sha256_file(path) != expected:
            raise ValueError(f"Source count mismatch or file changed: {name}")
    combined = combine(reports["exact"], reports["title"], reports["near"], references)
    if any(sha256_file(path) != hashes[key] for key, path in inputs.items()):
        raise ValueError("An input report changed")
    result = {
        "status": "review-only",
        "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {key: {"path": str(path), "sha256": hashes[key]} for key, path in inputs.items()},
        "counts": {"groups": len(combined["groups"]),
                   "records_in_groups": combined["records_in_groups"],
                   "relationship_edges": combined["relationship_edge_counts"]},
        "groups": combined["groups"],
        "limitations": [
            "Connected groups combine possible exact-text, same-title and near-text relationships; they are not confirmed works.",
            "Same-title songs need not be duplicates, and transitive members may not be directly similar.",
            "Records not listed are not verified unique; other relationship methods and sources remain unchecked.",
            "Groups are review references, not final split assignments or training approval.",
        ],
    }
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return result


if __name__ == "__main__":
    print(json.dumps(audit(INPUTS, OUTPUT)["counts"]))
