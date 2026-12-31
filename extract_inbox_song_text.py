"""Extract review-only song text from the two archived song collections.

Requires mwparserfromhell 0.7.3. Originals are never modified.
"""

import hashlib
import html
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import mwparserfromhell


WORKSPACE = Path(r"E:\TeluguLLM")
WIKISOURCE = WORKSPACE / "01_raw" / "text" / "songs" / "wikimedia-song-collections-2026-12-30"
IEEE = WORKSPACE / "01_raw" / "text" / "songs" / "ieee-annamayya-lyrical-2026-12-30"
OUTPUT = WORKSPACE / "02_extracted" / "songs-inbox-extraction-2026-12-30"
SONG_COLUMNS = ["Pallavi"] + [f"Charanam{number}" for number in range(1, 16)]


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def extract_wikitext(wikitext):
    code = mwparserfromhell.parse(wikitext)
    links = code.filter_wikilinks(recursive=True)
    visible_links = 0
    for link in links:
        title = str(link.title).strip().lstrip(":").casefold()
        if title.startswith(("category:", "వర్గం:", "file:", "image:", "దస్త్రం:")):
            code.remove(link, recursive=True)
        else:
            visible_links += 1
    templates = len(code.filter_templates(recursive=True))
    for tag in reversed(code.filter_tags(recursive=True)):
        name = str(tag.tag).strip().casefold()
        if name in {"br", "hr"}:
            code.replace(tag, "\n", recursive=True)
        elif name in {"div", "p", "li", "h1", "h2", "h3", "h4", "h5", "h6"}:
            code.replace(tag, "\n" + str(tag.contents or "") + "\n", recursive=True)
    text = html.unescape(str(code.strip_code(normalize=False, collapse=False))).strip()
    flags = ["manual_quality_and_rights_review_required"]
    if not text:
        flags.append("empty_extracted_text")
    if visible_links >= 8:
        flags.append("possible_navigation_or_index_page")
    if "{{" in text or "}}" in text:
        flags.append("unresolved_markup")
    if templates:
        flags.append("templates_not_expanded_review_source")
    return text, flags


def verify_wiki_sources(source):
    manifest_path = source / "manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("status") != "complete_review_only":
        raise ValueError("Wikisource input collection is not complete and review-only")
    index = source / "wikisource" / "page-index.jsonl"
    if sha256_file(index) != manifest["wikisource"]["index_sha256"]:
        raise ValueError("Wikisource page index checksum mismatch")
    response_hashes = {item["file"].replace("\\", "/"): item["sha256"]
                       for item in manifest["api_responses"]}
    return manifest, index, response_hashes


def extract_wikisource(source, destination):
    manifest, index, hashes = verify_wiki_sources(source)
    rows = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines()]
    ids = [row["page_id"] for row in rows]
    if len(ids) != len(set(ids)) or len(ids) != manifest["wikisource"]["listed_pages"]:
        raise ValueError("Wikisource index has duplicate or missing page IDs")
    destination.mkdir(parents=True, exist_ok=False)
    output = destination / "songs.jsonl"
    temporary = destination / "songs.jsonl.partial"
    cached = {}
    flag_counts = Counter()
    collections = Counter()
    with temporary.open("x", encoding="utf-8", newline="\n") as out:
        for row in rows:
            relative = "wikisource/" + row["raw_response"].replace("\\", "/")
            path = source / Path(relative)
            if relative not in hashes:
                raise ValueError(f"Unregistered Wikisource response: {relative}")
            if relative not in cached:
                if sha256_file(path) != hashes[relative]:
                    raise ValueError(f"Wikisource response checksum mismatch: {relative}")
                response = read_json(path)
                pages = response["query"]["pages"]
                cached[relative] = {page["pageid"]: page for page in pages}
                if len(cached[relative]) != len(pages):
                    raise ValueError(f"Duplicate page IDs in response: {relative}")
            page = cached[relative][row["page_id"]]
            revision = page["revisions"][0]
            wikitext = revision["slots"]["main"]["content"]
            if revision["revid"] != row["revision_id"] or sha256_text(wikitext) != row["wikitext_sha256"]:
                raise ValueError(f"Wikisource revision mismatch: {row['page_id']}")
            text, flags = extract_wikitext(wikitext)
            flag_counts.update(flags)
            collections.update(row["collections"])
            record = {
                "source_id": "telugu-wikisource-classical-songs",
                "page_id": row["page_id"],
                "title": row["title"],
                "collections": row["collections"],
                "source_url": row["source_url"],
                "revision_id": row["revision_id"],
                "revision_url": row["revision_url"],
                "history_url": row["history_url"],
                "raw_response": str(path),
                "source_wikitext_sha256": row["wikitext_sha256"],
                "text": text,
                "text_sha256": sha256_text(text),
                "quality_flags": flags,
                "rights_status": "needs-item-and-edition-review",
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    if dict(collections) != manifest["wikisource"]["per_collection"]:
        raise ValueError("Wikisource collection counts differ from the source inventory")
    temporary.rename(output)
    return {
        "records": len(rows),
        "collections": dict(collections),
        "quality_flags": dict(flag_counts),
        "source_index": str(index),
        "source_index_sha256": manifest["wikisource"]["index_sha256"],
        "output": str(output),
        "output_sha256": sha256_file(output),
        "source_license_note": "Site advertises CC BY-SA 4.0; each work and edition requires review and attribution.",
    }


def extract_ieee(source, destination):
    manifest = read_json(source / "manifest.json")
    if manifest.get("status") != "complete_review_only":
        raise ValueError("IEEE input collection is not complete and review-only")
    input_path = source / manifest["file"]
    if sha256_file(input_path) != manifest["sha256"]:
        raise ValueError("IEEE source checksum mismatch")
    data = read_json(input_path)
    if not isinstance(data, dict) or not all(isinstance(value, dict) for value in data.values()):
        raise ValueError("Expected column-oriented JSON")
    if not set(SONG_COLUMNS).issubset(data):
        raise ValueError("IEEE source is missing song-text columns")
    keys = set(data["Pallavi"])
    if len(keys) != manifest["record_count"] or any(set(column) != keys for column in data.values()):
        raise ValueError("IEEE source columns have missing or misaligned row IDs")
    if any(not key.isdecimal() for key in keys):
        raise ValueError("IEEE source has a nonnumeric row ID")
    destination.mkdir(parents=True, exist_ok=False)
    output = destination / "songs.jsonl"
    temporary = destination / "songs.jsonl.partial"
    flag_counts = Counter()
    with temporary.open("x", encoding="utf-8", newline="\n") as out:
        for key in sorted(keys, key=int):
            fields = {name: column[key] for name, column in data.items()}
            if any(not isinstance(fields[name], (str, type(None))) for name in SONG_COLUMNS):
                raise ValueError(f"Unexpected song-text value in source row {key}")
            parts = [fields[name] for name in SONG_COLUMNS if fields[name] is not None and fields[name].strip()]
            text = "\n\n".join(parts)
            flags = ["manual_quality_and_rights_review_required"]
            if not fields["Pallavi"] or not fields["Pallavi"].strip():
                flags.append("missing_pallavi")
            if not any(fields[name] and fields[name].strip() for name in SONG_COLUMNS[1:]):
                flags.append("no_nonempty_charanam")
            if not text:
                flags.append("empty_extracted_text")
            flag_counts.update(flags)
            record = {
                "source_id": "ieee-annamayya-lyrical",
                "source_row_id": key,
                "source_url": manifest["source_url"],
                "source_file": str(input_path),
                "source_file_sha256": manifest["sha256"],
                "source_fields": fields,
                "text": text,
                "text_sha256": sha256_text(text),
                "quality_flags": flags,
                "rights_status": "needs-source-and-edition-review",
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.rename(output)
    return {
        "records": len(keys),
        "source_columns": list(data),
        "quality_flags": dict(flag_counts),
        "source_file": str(input_path),
        "source_file_sha256": manifest["sha256"],
        "output": str(output),
        "output_sha256": sha256_file(output),
        "source_license_note": "Dataset lists CC BY 4.0; source and underlying editions require review and attribution.",
    }


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    if len(sys.argv) != 1:
        raise SystemExit("Usage: python extract_inbox_song_text.py")
    OUTPUT.mkdir(parents=False, exist_ok=False)
    manifest = {
        "status": "in_progress",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_ready": False,
        "rights_status": "needs-review",
        "parser": f"mwparserfromhell {mwparserfromhell.__version__}",
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256_file(Path(__file__)),
        "notes": "Review-only extraction; no deduplication or rights approval. Template content was not expanded; source records remain authoritative.",
    }
    write_json(OUTPUT / "manifest.json", manifest)
    try:
        manifest["wikisource"] = extract_wikisource(WIKISOURCE, OUTPUT / "wikisource")
        write_json(OUTPUT / "manifest.json", manifest)
        manifest["annamayya"] = extract_ieee(IEEE, OUTPUT / "annamayya")
        manifest["status"] = "complete_review_only"
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(OUTPUT / "manifest.json", manifest)
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        write_json(OUTPUT / "manifest.json", manifest)
        raise
    print(json.dumps({
        "output": str(OUTPUT),
        "wikisource_records": manifest["wikisource"]["records"],
        "annamayya_records": manifest["annamayya"]["records"],
        "wikisource_quality_flags": manifest["wikisource"]["quality_flags"],
        "annamayya_quality_flags": manifest["annamayya"]["quality_flags"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
