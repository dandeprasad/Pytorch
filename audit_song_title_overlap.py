"""Find possible same-title songs without copying their lyrics or titles."""

import hashlib
import json
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from prepare_indiccorpv2_candidate import sha256_file


WORKSPACE = Path(r"E:\TeluguLLM")
AUDIT = WORKSPACE / "manifests" / "song-quality-audit-2026-12-31.json"
OUTPUT = WORKSPACE / "manifests" / "song-title-grouping-audit-2026-12-31.json"


def audit(audit_path, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    prior = json.loads(audit_path.read_text(encoding="utf-8"))
    if prior["status"] != "review-only" or prior["training_ready"] is not False:
        raise ValueError("Unexpected song audit status")
    groups = defaultdict(list)
    stats = {}
    for collection in ("wikisource", "annamayya"):
        meta = prior["collections"][collection]
        source = Path(meta["input"])
        if sha256_file(source) != meta["input_sha256"]:
            raise ValueError(f"Song input checksum mismatch: {source}")
        count = 0
        missing = 0
        with source.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                row = json.loads(line)
                title = row["title"] if collection == "wikisource" else row["source_fields"]["Pallavi"]
                if not isinstance(title, str):
                    raise ValueError(f"Invalid title at {source}:{number}")
                normalized = " ".join(unicodedata.normalize("NFC", title).split()).casefold()
                count += 1
                if not normalized:
                    missing += 1
                    continue
                digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                identity = str(row["page_id"] if collection == "wikisource" else row["source_row_id"])
                groups[digest].append({"collection": collection, "extracted_line": number, "source_id": identity})
        if count != meta["counts"]["records"] or sha256_file(source) != meta["input_sha256"]:
            raise ValueError(f"Song source changed or record count mismatch: {source}")
        stats[collection] = {"input": str(source), "input_sha256": meta["input_sha256"],
                             "records": count, "empty_titles": missing}
    matches = [{"normalized_title_sha256": digest, "records": refs}
               for digest, refs in sorted(groups.items()) if len(refs) > 1]
    cross = sum(len({ref["collection"] for ref in group["records"]}) > 1 for group in matches)
    result = {
        "status": "review-only",
        "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "prior_audit": str(audit_path),
        "prior_audit_sha256": sha256_file(audit_path),
        "collections": stats,
        "counts": {"matching_title_groups": len(matches), "cross_collection_groups": cross},
        "matching_title_groups": matches,
        "processing": [
            "Compare title fields after NFC, whitespace collapse and case folding.",
            "Keep only hashes and source references; do not copy titles or lyrics.",
        ],
        "limitations": [
            "A title match is a possible relationship, not proof that two works are identical.",
            "Different titles, variants, OCR differences and similar lyrics may refer to the same work.",
            "This is not a near-duplicate or benchmark-leakage check and does not assign groups or splits.",
            "The records remain review-only and are not approved for training.",
        ],
    }
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return result


if __name__ == "__main__":
    report = audit(AUDIT, OUTPUT)
    print(json.dumps(report["counts"]))
