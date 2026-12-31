"""Create a separate, read-only review list for a Sangraha pilot."""

import argparse
import collections
import hashlib
import html
import json
import re
import tempfile
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq

from prepare_sangraha_documents import sha256_file


FLAGS = {
    "short": "Under 100 characters",
    "single_line": "Single line, at most 120 characters",
    "unknown": "Contains <unk> markers",
    "wiki": "Possible wiki-link markers",
    "template": "Possible template markers",
    "script": "Less than half of letters in Telugu block",
    "email": "Possible email pattern",
    "conflict": "Conflicting document ID",
    "variant": "Possible punctuation/spacing/case variant",
}
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def variant_hash(text):
    compact = "".join(
        char for char in text.casefold()
        if unicodedata.category(char)[0] not in "PZ" and not char.isspace()
    )
    return hashlib.sha256(compact.encode("utf-8")).digest()


def records(pilot, manifest):
    for file in manifest["files"]:
        path = pilot / file["output_file"]
        if sha256_file(path) != file["output_sha256"]:
            raise ValueError(f"Pilot file checksum mismatch: {path}")
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=1024, columns=["doc_id", "text", "source_file", "source_row"]
        ):
            yield from batch.to_pylist()


def create_review_list(pilot, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    manifest = json.loads((pilot / "manifest.json").read_text(encoding="utf-8"))
    conflict_path = pilot / manifest["conflict_report"]["file"]
    if sha256_file(conflict_path) != manifest["conflict_report"]["sha256"]:
        raise ValueError(f"Conflict report checksum mismatch: {conflict_path}")
    conflicts = {
        (entry["source_file"], entry["source_row"])
        for entry in (
            json.loads(line) for line in conflict_path.read_text(encoding="utf-8").splitlines()
        )
    }

    variants = collections.defaultdict(list)
    for row in records(pilot, manifest):
        digest = hashlib.sha256(row["text"].encode("utf-8")).digest()
        variants[variant_hash(row["text"])].append(
            ((row["source_file"], row["source_row"]), digest)
        )
    variant_rows = {
        key
        for group in variants.values()
        if len(group) > 1 and len({digest for _, digest in group}) > 1
        for key, _ in group
    }
    del variants

    counts = collections.Counter()
    rows = []
    for row in records(pilot, manifest):
        text = row["text"]
        key = (row["source_file"], row["source_row"])
        letters = [char for char in text if char.isalpha()]
        unknown = len(re.findall(r"<unk>", text, flags=re.IGNORECASE))
        flags = []
        if len(text) < 100:
            flags.append("short")
        if "\n" not in text and len(text) <= 120:
            flags.append("single_line")
        if unknown:
            flags.append("unknown")
        if "[[" in text or "]]" in text:
            flags.append("wiki")
        if "{{" in text or "}}" in text:
            flags.append("template")
        if letters and sum("\u0c00" <= char <= "\u0c7f" for char in letters) / len(letters) < 0.5:
            flags.append("script")
        if EMAIL.search(text):
            flags.append("email")
        if key in conflicts:
            flags.append("conflict")
        if key in variant_rows:
            flags.append("variant")
        if not flags:
            continue
        counts.update(flags)
        title = text.splitlines()[0][:120]
        search = f"{row['source_file']} {row['source_row']} {row['doc_id']} {title}"
        reasons = "; ".join(
            FLAGS[flag] + (f" ({unknown})" if flag == "unknown" else "") for flag in flags
        )
        rows.append(
            f'<tr data-flags="{html.escape(" ".join(flags), quote=True)}" '
            f'data-search="{html.escape(search.casefold(), quote=True)}">'
            f"<td>{html.escape(row['source_file'])}<br>row {row['source_row']}"
            f"<br><small>{html.escape(row['doc_id'])}</small></td>"
            f"<td>{html.escape(reasons)}</td>"
            f"<td><details><summary>{html.escape(title)}</summary>"
            f"<pre>{html.escape(text)}</pre></details></td></tr>"
        )

    options = '<option value="">All flags</option>' + "".join(
        f'<option value="{key}">{html.escape(label)} ({counts[key]})</option>'
        for key, label in FLAGS.items()
    )
    summary = "".join(
        f"<li>{html.escape(label)}: {counts[key]:,}</li>" for key, label in FLAGS.items()
    )
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sangraha pilot review list</title>
<style>
body{{font:16px/1.5 system-ui;max-width:1400px;margin:auto;padding:20px}}
table{{border-collapse:collapse;width:100%;table-layout:fixed}}th,td{{border:1px solid #ccc;padding:8px;vertical-align:top;overflow-wrap:anywhere}}
th{{background:#eee}}th:first-child{{width:22%}}th:nth-child(2){{width:25%}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit;background:#f4f6f7;padding:12px}}
summary{{cursor:pointer}}input,select{{font:inherit;margin:5px;padding:5px;max-width:95%}}
</style></head><body>
<h1>Sangraha pilot: flagged documents</h1>
<p>{len(rows):,} documents flagged from {manifest['counts']['kept_rows']:,} retained pilot documents.
Flags overlap and are suggestions for review, not proof of defects.
Original and pilot data are unchanged; source row numbers are zero-based.</p>
<p>Open a title to see its complete retained text. This local file may include personal information;
keep it private. It does not record review decisions or update the stage tracker.</p>
<details><summary>Flag counts and definitions</summary><ul>{summary}</ul>
<p>Variant matching removes punctuation and whitespace and ignores letter case; it is not a comprehensive near-duplicate check.
Email, wiki and template patterns may be false positives. Low Telugu-block ratio does not imply poor quality.</p></details>
<label>Filter <select id="flag">{options}</select></label>
<label>Search source file, row, ID or title <input id="search" type="search"></label>
<p id="count"></p>
<table><thead><tr><th>Source and ID</th><th>Flags</th><th>Document</th></tr></thead>
<tbody id="rows">{''.join(rows)}</tbody></table>
<script>
const flag = document.getElementById('flag'), search = document.getElementById('search');
const rows = Array.from(document.querySelectorAll('#rows tr'));
function filter() {{
  const term = search.value.toLowerCase().trim(); let shown = 0;
  for (const row of rows) {{
    const visible = (!flag.value || row.dataset.flags.split(' ').includes(flag.value)) &&
      (!term || row.dataset.search.includes(term));
    row.hidden = !visible; if (visible) shown++;
  }}
  document.getElementById('count').textContent = `Showing ${{shown}} of ${{rows.length}} flagged documents.`;
}}
flag.addEventListener('change', filter); search.addEventListener('input', filter); filter();
</script></body></html>"""
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, prefix=output.name + ".building-",
        delete=False,
    ) as stream:
        stream.write(document)
        staging = Path(stream.name)
    staging.rename(output)
    print(f"Review list: {output}; flagged documents: {len(rows):,}")
    print(dict(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    create_review_list(args.pilot, args.output)


if __name__ == "__main__":
    main()
