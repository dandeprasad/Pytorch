"""Create a complete local review page for the Telugu History screening queue."""

from __future__ import annotations

import argparse
import html
import json
import tempfile
from pathlib import Path

import pyarrow.parquet as pq

from prepare_sangraha_documents import sha256_file
from screen_history_telugu_ratio import classify


def load_pending(screened_dir: Path) -> tuple[list[dict], str]:
    manifest_path = screened_dir / "manifest.json"
    manifest_hash = sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = []
    checked_files = []
    seen = set()
    for file in manifest["files"]:
        entry = file["outputs"]["pending"]
        if Path(entry["file"]).name != entry["file"]:
            raise ValueError("Invalid pending filename")
        input_path = screened_dir / entry["file"]
        if sha256_file(input_path) != entry["sha256"]:
            raise ValueError(f"Pending file checksum mismatch: {input_path}")
        source_name = Path(file["input_file"]).name
        count = 0
        for batch in pq.ParquetFile(input_path).iter_batches(batch_size=1024):
            for row in batch.to_pylist():
                category, telugu, total = classify(row["text"])
                if (
                    category != "pending"
                    or row["telugu_letters_marks"] != telugu
                    or row["all_letters_marks"] != total
                    or row["source_file"] != source_name
                ):
                    raise ValueError(f"Invalid pending record in {input_path}")
                key = (row["source_file"], row["source_row"])
                if key in seen:
                    raise ValueError(f"Duplicate source row: {key}")
                seen.add(key)
                rows.append(row)
                count += 1
        if count != file["counts"]["pending"]:
            raise ValueError(f"Pending count mismatch: {input_path}")
        checked_files.append((input_path, entry["sha256"]))
    if len(rows) != manifest["counts"]["pending"]:
        raise ValueError("Total pending count does not match the manifest")
    if sha256_file(manifest_path) != manifest_hash:
        raise RuntimeError("Screening manifest changed during review generation")
    for path, digest in checked_files:
        if sha256_file(path) != digest:
            raise RuntimeError(f"Pending file changed during review generation: {path}")
    return rows, manifest_hash


def create_review(screened_dir: Path, output: Path) -> int:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    rows, manifest_hash = load_pending(screened_dir)

    def card(row: dict) -> str:
        source_file = html.escape(str(row["source_file"]), quote=True)
        passage_id = html.escape(str(row["passage_id"]), quote=True)
        source_key = html.escape(str(row["source_key"]))
        title = (
            f"{passage_id} — {source_key}, pages "
            f"{html.escape(str(row['pdf_page_first']))}–{html.escape(str(row['pdf_page_last']))}"
        )
        percent = 100 * row["telugu_letters_marks"] / row["all_letters_marks"]
        return (
            f'<li class="passage" data-source="{source_file}" data-row="{row["source_row"]}" '
            f'data-id="{passage_id}"><details><summary>{title}</summary>'
            f"<p>Source: {source_file}; zero-based row: {row['source_row']}; "
            f"source label: {html.escape(str(row['script']))}; Telugu: {percent:.2f}% "
            f"({row['telugu_letters_marks']} / {row['all_letters_marks']} letter/mark code points).</p>"
            f"<pre>{html.escape(row['text'])}</pre>"
            '<label>Decision <select class="decision">'
            '<option value="unreviewed">Not reviewed</option>'
            '<option value="accept">Accept for candidate</option>'
            '<option value="skip">Skip from candidate</option>'
            '<option value="needs_review">Needs more review</option></select></label>'
            '<label class="note-label">Notes <textarea class="note" rows="2" '
            'maxlength="5000"></textarea></label></details></li>'
        )

    source_names = sorted({row["source_file"] for row in rows})
    options = '<option value="">All source files</option>' + "".join(
        f'<option value="{html.escape(name, quote=True)}">{html.escape(name)}</option>'
        for name in source_names
    )
    script = r"""
const cards = Array.from(document.querySelectorAll('.passage'));
const sourceFilter = document.getElementById('source-filter');
const decisionFilter = document.getElementById('decision-filter');
const search = document.getElementById('search');
const status = document.getElementById('status');
let dirty = false;
function key(source, row) { return JSON.stringify([source, row]); }
const byKey = new Map(cards.map(card => [key(card.dataset.source, Number(card.dataset.row)), card]));
function refresh() {
  const term = search.value.trim().toLowerCase();
  let visible = 0, reviewed = 0;
  for (const card of cards) {
    const decision = card.querySelector('.decision').value;
    if (decision !== 'unreviewed') reviewed++;
    const matches = (!sourceFilter.value || card.dataset.source === sourceFilter.value) &&
      (!decisionFilter.value || decision === decisionFilter.value) &&
      (!term || card.textContent.toLowerCase().includes(term));
    card.hidden = !matches;
    if (matches) visible++;
  }
  document.getElementById('counts').textContent =
    `Showing ${visible} of ${cards.length}; ${reviewed} have a decision.`;
}
for (const filter of [sourceFilter, decisionFilter, search]) {
  filter.addEventListener('input', refresh);
  filter.addEventListener('change', refresh);
}
for (const card of cards) {
  for (const field of card.querySelectorAll('.decision, .note')) {
    field.addEventListener('input', () => { dirty = true; refresh(); });
    field.addEventListener('change', () => { dirty = true; refresh(); });
  }
}
document.getElementById('export').addEventListener('click', () => {
  const decisions = cards.map(card => ({
    source_file: card.dataset.source,
    source_row: Number(card.dataset.row),
    passage_id: card.dataset.id,
    decision: card.querySelector('.decision').value,
    notes: card.querySelector('.note').value
  })).filter(item => item.decision !== 'unreviewed' || item.notes.trim());
  const blob = new Blob([JSON.stringify({version: 1, manifest_sha256: expectedManifest, decisions}, null, 2)],
    {type: 'application/json'});
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url; link.download = 'telugu-history-review-decisions.json';
  document.body.appendChild(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  status.textContent = `Export requested for ${decisions.length} items. Confirm the file downloaded.`;
});
document.getElementById('import').addEventListener('change', async event => {
  const file = event.target.files[0];
  if (!file) return;
  if (dirty && !window.confirm('Import will replace your current choices and notes. Continue?')) {
    event.target.value = ''; return;
  }
  let data;
  try { data = JSON.parse(await file.text()); }
  catch (error) { status.textContent = 'Could not read a valid JSON decisions file.'; event.target.value = ''; return; }
  const validDecisions = new Set(['unreviewed', 'accept', 'skip', 'needs_review']);
  const updates = new Map();
  if (!data || data.version !== 1 || data.manifest_sha256 !== expectedManifest ||
      !Array.isArray(data.decisions)) {
    status.textContent = 'This decisions file does not match this review.';
    event.target.value = ''; return;
  }
  for (const item of data.decisions) {
    if (!item || typeof item.source_file !== 'string' || !Number.isSafeInteger(item.source_row) ||
        typeof item.passage_id !== 'string' || !validDecisions.has(item.decision) ||
        typeof item.notes !== 'string' || item.notes.length > 5000) {
      status.textContent = 'Invalid decision record; nothing was imported.';
      event.target.value = ''; return;
    }
    const rowKey = key(item.source_file, item.source_row);
    const card = byKey.get(rowKey);
    if (!card || card.dataset.id !== item.passage_id || updates.has(rowKey)) {
      status.textContent = 'Unknown or duplicate passage; nothing was imported.';
      event.target.value = ''; return;
    }
    updates.set(rowKey, item);
  }
  for (const card of cards) {
    const item = updates.get(key(card.dataset.source, Number(card.dataset.row)));
    card.querySelector('.decision').value = item ? item.decision : 'unreviewed';
    card.querySelector('.note').value = item ? item.notes : '';
  }
  dirty = false; refresh();
  status.textContent = `Imported ${updates.size} decisions or notes.`;
  event.target.value = '';
});
window.addEventListener('beforeunload', event => {
  if (dirty) { event.preventDefault(); event.returnValue = ''; }
});
refresh();
"""
    document = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Telugu History pending passage review</title>"
        "<style>body{font:16px/1.5 system-ui;max-width:1100px;margin:auto;padding:20px}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f7;padding:12px}"
        "li{margin:12px 0}summary{cursor:pointer}select,input,textarea,button{font:inherit}"
        ".note-label{display:block;margin-top:8px}textarea{display:block;width:100%;max-width:700px}"
        "[hidden]{display:none}</style></head><body>"
        "<h1>Telugu History: passages set aside for review</h1>"
        f"<p>All {len(rows):,} passages with Telugu letters or marks at 40% or less "
        "of all letter/mark code points in files 00001–00008. Open a title to read "
        "its complete original text, provenance, source label and exact counts.</p>"
        "<p>The ratio is not a language or quality assessment. The 16,353 accepted "
        "candidates and previous translation-review items are not included here; "
        "all data still requires quality, rights and privacy review.</p>"
        "<p><strong>Choices are not saved automatically.</strong> Export the decisions "
        "file before closing; import it to resume. Choices do not change the dataset "
        "or stage tracker. This page and exported notes may contain private information.</p>"
        f'<label>Source <select id="source-filter">{options}</select></label> '
        '<label>Decision <select id="decision-filter"><option value="">All</option>'
        '<option value="unreviewed">Not reviewed</option><option value="accept">Accept for candidate</option>'
        '<option value="skip">Skip from candidate</option><option value="needs_review">Needs more review</option>'
        '</select></label> <label>Search <input id="search" type="search"></label>'
        '<p><button id="export" type="button">Export decisions</button> '
        '<label>Import decisions <input id="import" type="file" accept=".json,application/json"></label></p>'
        '<p id="status" role="status"></p><p id="counts"></p><ol>'
        + "".join(card(row) for row in rows)
        + "</ol><script>const expectedManifest = " + json.dumps(manifest_hash)
        + ";" + script + "</script></body></html>"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as temp:
        staging = Path(temp) / output.name
        staging.write_text(document, encoding="utf-8")
        staging.rename(output)
    print(f"Review page: {output}; passages: {len(rows)}")
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screened_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    create_review(args.screened_dir, args.output)
