"""Audit extracted song metadata without copying lyrics or approving rights."""

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


WORKSPACE = Path(r"E:\TeluguLLM")
SOURCE = WORKSPACE / "02_extracted" / "songs-inbox-extraction-2026-12-30"
OUTPUT = WORKSPACE / "manifests" / "song-quality-audit-2026-12-31.json"
TELUGU = re.compile(r"[\u0c00-\u0c7f]")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit(source_dir, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    manifest_path = source_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["status"] != "complete_review_only" or manifest["training_ready"] is not False:
        raise ValueError("Song extraction is not marked review-only")
    groups = defaultdict(list)
    findings = []
    stats = {}
    for collection in ("wikisource", "annamayya"):
        meta = manifest[collection]
        source = source_dir / collection / "songs.jsonl"
        if sha256_file(source) != meta["output_sha256"]:
            raise ValueError(f"Extracted song checksum mismatch: {source}")
        counts = Counter()
        identities = set()
        with source.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                row = json.loads(line)
                identity = str(row["page_id"] if collection == "wikisource" else row["source_row_id"])
                if identity in identities:
                    raise ValueError(f"Duplicate source identifier: {collection}:{identity}")
                identities.add(identity)
                text = row["text"]
                if not isinstance(text, str) or hashlib.sha256(text.encode("utf-8")).hexdigest() != row["text_sha256"]:
                    raise ValueError(f"Invalid text or text checksum: {collection}:{identity}")
                flags = [flag for flag in row["quality_flags"]
                         if flag != "manual_quality_and_rights_review_required"]
                if not TELUGU.search(text):
                    flags.append("without_telugu_block")
                if "\ufffd" in text:
                    flags.append("replacement_character")
                if CONTROL.search(text):
                    flags.append("control_character")
                if not unicodedata.is_normalized("NFC", text):
                    flags.append("not_nfc")
                flags = list(dict.fromkeys(flags))
                reference = {"collection": collection, "source_id": identity, "extracted_line": line_number}
                if flags:
                    findings.append({**reference, "flags": flags})
                    counts["records_with_findings"] += 1
                    counts.update(flags)
                normalized = " ".join(unicodedata.normalize("NFC", text).split())
                if normalized:
                    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                    groups[digest].append(reference)
                counts["records"] += 1
        if counts["records"] != meta["records"] or sha256_file(source) != meta["output_sha256"]:
            raise ValueError(f"Song extraction count or checksum changed: {collection}")
        stats[collection] = {"input": str(source), "input_sha256": meta["output_sha256"],
                             "counts": dict(counts)}
    duplicates = [{"normalized_text_sha256": digest, "records": records}
                  for digest, records in groups.items() if len(records) > 1]
    audit_result = {
        "status": "review-only",
        "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "extraction_manifest": str(manifest_path),
        "extraction_manifest_sha256": sha256_file(manifest_path),
        "collections": stats,
        "findings": findings,
        "possible_exact_duplicate_groups": duplicates,
        "processing": [
            "Verify source JSONL and each stored text hash; retain only IDs and quality metadata in this audit.",
            "Propagate extraction flags and check Telugu-block presence, replacement/control characters and NFC.",
            "Compare nonempty text after NFC and whitespace collapse; report groups without deleting records.",
        ],
        "limitations": [
            "The audit contains no lyrics and does not change or relocate source data.",
            "A character check is not language, completeness, OCR, translation or quality validation.",
            "Exact normalized matches are only review candidates; similar texts may not match.",
            "Template expansion, attribution, item and edition rights, privacy and intended use require review.",
            "No dataset or record is approved for training.",
        ],
    }
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(audit_result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return audit_result


if __name__ == "__main__":
    result = audit(SOURCE, OUTPUT)
    print(json.dumps({"collections": {key: value["counts"] for key, value in result["collections"].items()},
                      "possible_duplicate_groups": len(result["possible_exact_duplicate_groups"])}))
