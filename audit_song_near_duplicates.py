"""Find possible related songs using exact Jaccard similarity of character shingles."""

import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from prepare_indiccorpv2_candidate import sha256_file


WORKSPACE = Path(r"E:\TeluguLLM")
PRIOR = WORKSPACE / "manifests" / "song-quality-audit-2026-12-31.json"
OUTPUT = WORKSPACE / "manifests" / "song-near-duplicate-audit-2026-12-31.json"
SHINGLE_SIZE = 5
MIN_LENGTH = 40
THRESHOLD_NUMERATOR = 4
THRESHOLD_DENOMINATOR = 5


def shingles(text):
    normalized = " ".join(unicodedata.normalize("NFC", text).split()).casefold()
    if len(normalized) < MIN_LENGTH:
        return set()
    return {normalized[i:i + SHINGLE_SIZE] for i in range(len(normalized) - SHINGLE_SIZE + 1)}


def qualifying_pairs(sets):
    """Return all pairs meeting the threshold, using an exact prefix filter."""
    frequencies = Counter(token for tokens in sets for token in tokens)
    postings = defaultdict(list)
    pairs = []
    for current, tokens in enumerate(sets):
        if not tokens:
            continue
        ordered = sorted(tokens, key=lambda token: (frequencies[token], token))
        minimum_overlap = (THRESHOLD_NUMERATOR * len(tokens) + THRESHOLD_DENOMINATOR - 1) // THRESHOLD_DENOMINATOR
        prefix_length = len(tokens) - minimum_overlap + 1
        candidates = set()
        for token in ordered[:prefix_length]:
            candidates.update(postings[token])
        for other in sorted(candidates):
            previous = sets[other]
            if THRESHOLD_DENOMINATOR * min(len(tokens), len(previous)) < (
                THRESHOLD_NUMERATOR * max(len(tokens), len(previous))
            ):
                continue
            intersection = len(tokens & previous)
            union = len(tokens) + len(previous) - intersection
            if THRESHOLD_DENOMINATOR * intersection >= THRESHOLD_NUMERATOR * union:
                pairs.append((other, current, intersection, union))
        for token in ordered[:prefix_length]:
            postings[token].append(current)
    return pairs


def connected_groups(pairs):
    parents = {}

    def find(item):
        parents.setdefault(item, item)
        while parents[item] != item:
            parents[item] = parents[parents[item]]
            item = parents[item]
        return item

    for left, right, _, _ in pairs:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parents[right_root] = left_root
    groups = defaultdict(list)
    for item in sorted(parents):
        groups[find(item)].append(item)
    return sorted(groups.values(), key=lambda group: group[0])


def audit(prior_path, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    prior_hash = sha256_file(prior_path)
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    if prior["status"] != "review-only" or prior["training_ready"] is not False:
        raise ValueError("Unexpected song audit status")
    references, token_sets = [], []
    sources = {}
    for collection in ("wikisource", "annamayya"):
        meta = prior["collections"][collection]
        path = Path(meta["input"])
        if sha256_file(path) != meta["input_sha256"]:
            raise ValueError(f"Input checksum mismatch: {path}")
        count = short = 0
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                row = json.loads(line)
                text = row["text"]
                if not isinstance(text, str) or hashlib.sha256(text.encode("utf-8")).hexdigest() != row["text_sha256"]:
                    raise ValueError(f"Invalid text or text hash: {path}:{number}")
                tokens = shingles(text)
                short += not bool(tokens)
                identity = str(row["page_id"] if collection == "wikisource" else row["source_row_id"])
                references.append({"collection": collection, "extracted_line": number, "source_id": identity})
                token_sets.append(tokens)
                count += 1
        if count != meta["counts"]["records"] or sha256_file(path) != meta["input_sha256"]:
            raise ValueError(f"Input count mismatch or file changed: {path}")
        sources[collection] = {"input": str(path), "sha256": meta["input_sha256"],
                               "records": count, "short_or_empty_not_compared": short}
    pairs = qualifying_pairs(token_sets)
    groups = connected_groups(pairs)
    result = {
        "status": "review-only",
        "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "prior_audit": str(prior_path),
        "prior_audit_sha256": prior_hash,
        "sources": sources,
        "method": {
            "normalization": "NFC, whitespace collapse, casefold",
            "shingle": "set of overlapping five Unicode code points",
            "minimum_normalized_codepoints": MIN_LENGTH,
            "jaccard_threshold": "4/5",
            "comparison": "exact Jaccard after lossless prefix filtering",
        },
        "counts": {
            "pairs": len(pairs),
            "cross_collection_pairs": sum(
                references[a]["collection"] != references[b]["collection"] for a, b, _, _ in pairs
            ),
            "groups": len(groups),
            "records_in_groups": sum(len(group) for group in groups),
        },
        "pairs": [{"left": references[a], "right": references[b], "intersection": i, "union": u}
                  for a, b, i, u in pairs],
        "groups": [[references[index] for index in group] for group in groups],
        "limitations": [
            "Pairs are similarity candidates, not confirmed duplicates or rights decisions.",
            "Groups are transitive connected components; not every pair within a group need meet the threshold.",
            "Short records, different wording, translations, shared works below the threshold and other sources are not covered.",
            "Wikisource extraction contains unexpanded templates, affecting comparisons.",
            "No records are changed, removed, split or approved for training.",
        ],
    }
    if sha256_file(prior_path) != prior_hash:
        raise ValueError("Prior audit changed")
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return result


if __name__ == "__main__":
    print(json.dumps(audit(PRIOR, OUTPUT)["counts"]))
