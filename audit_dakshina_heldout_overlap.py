"""Audit Dakshina candidates against selected official held-out records."""

import gzip
import json
import re
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from audit_arc_exact_overlap import normalize
from audit_privacy_indicators import indicators
from prepare_indiccorpv2_candidate import sha256_file, write_json


ROOT = Path(r"E:\TeluguLLM")
RAW = ROOT / "01_raw" / "text" / "telugu" / "additional" / "dakshina"
MANIFEST = ROOT / "03_clean" / "dakshina-train-candidate-v1" / "manifest.json"
CHECKSUMS = ROOT / "checks" / "google-dakshina.sha256"
OUTPUT = ROOT / "manifests" / "dakshina-heldout-overlap-2026-12-31"
HELDOUT = {
    "wiki_valid": ("native_script_wikipedia", "te.wiki-filt.valid.text.shuf.txt.gz", "native"),
    "romanized_dev_native": ("romanized", "te.romanized.rejoined.dev.native.txt", "native"),
    "romanized_test_native": ("romanized", "te.romanized.rejoined.test.native.txt", "native"),
    "romanized_validation_native": ("romanized", "te.romanized.split.validation.native.txt", "native"),
    "lexicon_dev": ("lexicons", "te.translit.sampled.dev.tsv", "lexicon"),
    "lexicon_test": ("lexicons", "te.translit.sampled.test.tsv", "lexicon"),
}
HISTORICAL_ROOT = Path(r"E:\huggingface_datasets\telugu\additional\dakshina")


def checksums(path):
    results = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        digest, separator, historical = line.partition("  ")
        if not separator or not re.fullmatch(r"[a-fA-F0-9]{64}", digest):
            raise ValueError("Malformed Dakshina checksum")
        relative = Path(historical).relative_to(HISTORICAL_ROOT)
        if relative in results:
            raise ValueError(f"Duplicate checksum: {relative}")
        results[relative] = digest.lower()
    return results


def load_heldout(raw, catalog):
    native, lex_pairs, lex_words = defaultdict(list), defaultdict(list), defaultdict(list)
    stats = {}
    for name, (directory, filename, kind) in HELDOUT.items():
        relative = Path(directory) / filename
        path = raw / relative
        digest = sha256_file(path)
        expected = catalog.get(relative)
        if expected is not None and digest != expected:
            raise ValueError(f"Held-out checksum mismatch: {path}")
        if expected is None and name != "wiki_valid":
            raise ValueError(f"Held-out checksum not recorded: {path}")
        opener = gzip.open if path.suffix == ".gz" else open
        count = 0
        with opener(path, "rt", encoding="utf-8", newline="") as stream:
            for count, line in enumerate(stream, 1):
                ref = {"set": name, "line": count}
                if kind == "native":
                    text = normalize(line.rstrip("\r\n"))
                    if not text:
                        raise ValueError(f"Empty held-out text: {name}:{count}")
                    native[text].append(ref)
                else:
                    fields = line.rstrip("\r\n").split("\t")
                    if len(fields) != 3:
                        raise ValueError(f"Invalid held-out lexicon row: {name}:{count}")
                    word, roman = map(normalize, fields[:2])
                    if not word or not roman:
                        raise ValueError(f"Empty held-out lexicon field: {name}:{count}")
                    lex_pairs[(word, roman)].append(ref)
                    lex_words[word].append(ref)
        if sha256_file(path) != digest:
            raise ValueError(f"Held-out file changed: {path}")
        stats[name] = {"path": str(path), "sha256": digest, "records": count,
                       "historical_checksum_verified": expected is not None}
    return native, lex_pairs, lex_words, stats


def scan_candidate(path, meta, kind, indexes, overlap, privacy):
    if sha256_file(path) != meta["output_sha256"]:
        raise ValueError(f"Candidate checksum mismatch: {path}")
    native, lex_pairs, lex_words = indexes
    counts = Counter({"records": 0, "overlap_records": 0, "privacy_records": 0})
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            if row["source_line"] != number:
                raise ValueError(f"Candidate source-line mismatch: {path}:{number}")
            if kind == "native_wikipedia":
                fields = {"text": row["text"]}
                links = {"exact_native_sentence": native.get(normalize(row["text"]), [])}
            else:
                values = row["fields"]
                if len(values) != 3:
                    raise ValueError(f"Invalid candidate lexicon row: {path}:{number}")
                fields = {"native": values[0], "roman": values[1]}
                word, roman = map(normalize, values[:2])
                links = {"exact_lexicon_pair": lex_pairs.get((word, roman), []),
                         "same_native_lexicon_word": lex_words.get(word, [])}
            links = {key: value for key, value in links.items() if value}
            flags = {key: indicators(value) for key, value in fields.items()}
            flags = {key: value for key, value in flags.items() if value}
            counts["records"] += 1
            if links:
                counts["overlap_records"] += 1
                counts.update(links.keys())
                overlap.write(json.dumps({"candidate": kind, "candidate_line": number,
                                          "heldout_matches": links}) + "\n")
            if flags:
                counts["privacy_records"] += 1
                counts.update({flag for values in flags.values() for flag in values})
                privacy.write(json.dumps({"candidate": kind, "candidate_line": number,
                                          "fields": flags}) + "\n")
    if counts["records"] != meta["counts"]["records"] or sha256_file(path) != meta["output_sha256"]:
        raise ValueError(f"Candidate count mismatch or file changed: {path}")
    return dict(counts)


def audit(raw, manifest_path, checksum_path, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    manifest_hash, checksum_hash = sha256_file(manifest_path), sha256_file(checksum_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["source_id"] != "google-dakshina" or manifest["split"] != "train" or manifest["training_ready"] is not False:
        raise ValueError("Unexpected Dakshina candidate")
    native, pairs, words, heldout = load_heldout(raw, checksums(checksum_path))
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    results = {}
    with (stage / "overlap.jsonl").open("x", encoding="utf-8", newline="\n") as overlap, \
            (stage / "privacy.jsonl").open("x", encoding="utf-8", newline="\n") as privacy:
        for kind in ("native_wikipedia", "transliteration_lexicon"):
            meta = manifest["datasets"][kind]
            path = manifest_path.parent / meta["output"]
            results[kind] = {"candidate_file": str(path), "sha256": meta["output_sha256"],
                             "counts": scan_candidate(path, meta, kind, (native, pairs, words), overlap, privacy)}
    if sha256_file(manifest_path) != manifest_hash or sha256_file(checksum_path) != checksum_hash:
        raise ValueError("Candidate manifest or checksum file changed")
    for meta in heldout.values():
        if sha256_file(Path(meta["path"])) != meta["sha256"]:
            raise ValueError("Held-out input changed during audit")
    report = {
        "status": "review-only", "training_ready": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_manifest": str(manifest_path), "candidate_manifest_sha256": manifest_hash,
        "checksum_file": str(checksum_path), "checksum_sha256": checksum_hash,
        "heldout": heldout, "candidates": results,
        "outputs": {name: {"file": f"{name}.jsonl", "sha256": sha256_file(stage / f"{name}.jsonl")}
                    for name in ("overlap", "privacy")},
        "method": "NFC, whitespace collapse and casefold; compare whole native sentences, lexicon pairs, and lexicon native words.",
        "limitations": [
            "The local Wikipedia validation file has no historical checksum; its recorded hash is a local baseline, not verified provenance.",
            "Same native lexicon words can have different romanizations; these are possible relationships, not necessarily duplicate pairs.",
            "Only selected held-out files and exact full-field comparisons are covered, not paraphrases or source-page relationships.",
            "Contact patterns detect only selected emails and Indian mobile numbers, can be false positives, and do not establish privacy safety.",
            "No records are altered, removed, split or approved for training.",
        ],
    }
    write_json(stage / "manifest.json", report)
    stage.rename(output)
    return report


if __name__ == "__main__":
    result = audit(RAW, MANIFEST, CHECKSUMS, OUTPUT)
    print(json.dumps({key: value["counts"] for key, value in result["candidates"].items()}))
