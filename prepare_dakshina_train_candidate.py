"""Rebuild split-preserving Dakshina training candidates from verified raw files."""

import gzip
import hashlib
import json
import re
import tempfile
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(r"E:\TeluguLLM")
RAW = ROOT / "01_raw" / "text" / "telugu" / "additional" / "dakshina"
CHECKSUMS = ROOT / "checks" / "google-dakshina.sha256"
CATALOG = ROOT / "manifests" / "catalog" / "google-dakshina-v1.json"
OUTPUT = ROOT / "03_clean" / "dakshina-train-candidate-v1"
INPUTS = {
    "native_wikipedia": Path("native_script_wikipedia") / "te.wiki-filt.train.text.shuf.txt.gz",
    "transliteration_lexicon": Path("lexicons") / "te.translit.sampled.train.tsv",
}
TELUGU = re.compile(r"[\u0c00-\u0c7f]")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_inputs(raw, checksums):
    recorded = {}
    old_root = r"E:\huggingface_datasets\telugu\additional\dakshina"
    for line in checksums.read_text(encoding="utf-8-sig").splitlines():
        digest, separator, name = line.partition("  ")
        if not separator or not re.fullmatch(r"[a-fA-F0-9]{64}", digest):
            raise ValueError("Malformed Dakshina checksum")
        try:
            relative = Path(name).relative_to(old_root)
        except ValueError as error:
            raise ValueError(f"Unexpected checksum path: {name}") from error
        if relative in recorded:
            raise ValueError(f"Duplicate checksum: {relative}")
        recorded[relative] = digest.lower()
    result = {}
    for kind, relative in INPUTS.items():
        path = raw / relative
        actual = sha256_file(path)
        if recorded.get(relative) != actual:
            raise ValueError(f"Missing or mismatched checksum: {path}")
        result[kind] = {"path": str(path), "sha256": actual}
    return result


def record_line(kind, line, line_number):
    raw = line.rstrip("\r\n")
    flags = []
    if kind == "native_wikipedia":
        text = unicodedata.normalize("NFC", raw)
        record = {"text": text}
        if not text.strip():
            flags.append("empty_text")
        if not TELUGU.search(text):
            flags.append("without_telugu_block")
    elif kind == "transliteration_lexicon":
        fields = [unicodedata.normalize("NFC", value) for value in raw.split("\t")]
        if len(fields) != 3:
            raise ValueError(f"Invalid lexicon row at line {line_number}")
        record = {"fields": fields}
        if any(not field.strip() for field in fields):
            flags.append("empty_field")
        if not TELUGU.search(fields[0]):
            flags.append("without_telugu_block")
    else:
        raise ValueError(f"Unexpected input type: {kind}")
    if "\ufffd" in raw:
        flags.append("replacement_character")
    if CONTROL.search(raw):
        flags.append("control_character")
    record["source_line"] = line_number
    record["quality_flags"] = flags
    return record


def prepare(inputs, output, catalog):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    print(f"Writing candidate to {stage}", flush=True)
    stats = {}
    for kind, source_info in inputs.items():
        path = Path(source_info["path"])
        if sha256_file(path) != source_info["sha256"]:
            raise ValueError(f"Source changed before processing: {path}")
        output_path = stage / f"{kind}.jsonl"
        counts = Counter()
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8", newline="") as source, \
                output_path.open("x", encoding="utf-8", newline="\n") as dest:
            for number, line in enumerate(source, 1):
                record = record_line(kind, line, number)
                counts.update(record["quality_flags"])
                counts["records"] += 1
                if record["quality_flags"]:
                    counts["records_with_flags"] += 1
                dest.write(json.dumps(record, ensure_ascii=False) + "\n")
        if sha256_file(path) != source_info["sha256"]:
            raise ValueError(f"Source changed during processing: {path}")
        stats[kind] = {
            "source": source_info, "output": output_path.name,
            "output_sha256": sha256_file(output_path), "counts": dict(counts),
        }
        print(f"{kind}: {counts['records']:,} records", flush=True)
    manifest = {
        "source_id": "google-dakshina",
        "status": "candidate-pending-quality-and-rights-review",
        "training_ready": False,
        "split": "train",
        "license": "CC-BY-SA-4.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "catalog": str(catalog), "catalog_sha256": sha256_file(catalog),
        "preparation_script": str(Path(__file__).resolve()),
        "preparation_script_sha256": sha256_file(Path(__file__)),
        "datasets": stats,
        "processing": [
            "Rebuilt from the two explicitly train-labeled raw files, not the mixed-split extraction.",
            "Preserve every source line, source line number, lexicon columns and corpus boundaries; normalize to NFC.",
            "Flag empty text, missing Telugu-block characters, replacement and control characters.",
        ],
        "limitations": [
            "No dev, test, validation, full Wikipedia, or unsplit files were included.",
            "Line-level provenance does not identify Wikipedia source pages.",
            "No quality, privacy, deduplication, source-group or benchmark leakage review was performed.",
            "CC BY-SA attribution and compatibility, and underlying source rights, require review.",
            "Do not use for training until quality, rights, privacy and split reviews are complete.",
        ],
    }
    (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    stage.rename(output)
    return manifest


def main():
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    if (catalog["source_id"] != "google-dakshina" or catalog["license_name"] != "CC-BY-SA-4.0"
            or catalog["rights_status"] != "approved"):
        raise ValueError("Unexpected Dakshina catalog source, license, or rights status")
    prepare(verified_inputs(RAW, CHECKSUMS), OUTPUT, CATALOG)


if __name__ == "__main__":
    main()
