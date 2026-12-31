"""Translate additional likely-English phrases in the mixed pilot for review."""

from __future__ import annotations

import argparse
import html
import json
import re
import sqlite3
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import ctranslate2
import sentencepiece as spm

from prepare_sangraha_documents import sha256_file
from translate_history_mixed_pilot import translate_spans


PHRASE = re.compile(r"[A-Za-z]+(?:[ '\u2019,;:\-]+[A-Za-z]+)*")
WORD = re.compile(r"[A-Za-z]+")
ENGLISH_MARKERS = frozenset(
    "and are as at be been being by could did do does for from had has have in into "
    "is it its may not of on or our shall should that the their there these they "
    "this those to was were which will with would you your".split()
)


def select_phrases(row: dict) -> list[dict]:
    original = row["text"]
    previous = row["translated_text"]
    shift = 0
    last_end = 0
    pending = []
    rebuilt = []
    for segment in row["translation_segments"]:
        start, end = segment["start"], segment["end"]
        if start < last_end or end < start or end > len(original) or original[start:end] != segment["original"]:
            raise ValueError(f"Invalid previous span for {row['passage_id']}")
        value = segment["translation"] if segment["translation"] is not None else segment["original"]
        rebuilt.extend([original[last_end:start], value])
        previous_start = start + shift
        if previous[previous_start:previous_start + len(value)] != value:
            raise ValueError(f"Previous translation mismatch for {row['passage_id']}")
        if segment["translation"] is None:
            pending.append((previous_start, previous_start + len(value)))
        shift += len(value) - len(segment["original"])
        last_end = end
    rebuilt.append(original[last_end:])
    if "".join(rebuilt) != previous:
        raise ValueError(f"Previous translation mismatch for {row['passage_id']}")

    selected = []
    start = 0
    for end, next_start in pending + [(len(previous), len(previous))]:
        for match in PHRASE.finditer(previous, start, end):
            text = match.group()
            words = WORD.findall(text.lower())
            if len(words) >= 3 and len(set(words) & ENGLISH_MARKERS) >= 2:
                selected.append({"start": match.start(), "end": match.end(), "original": text})
        start = next_start
    return selected


def translate_rows(
    rows: list[dict], tokenizer, translator, cached: dict | None = None, on_batch=None
) -> tuple[list[dict], int]:
    selections = [select_phrases(row) for row in rows]
    unique = dict.fromkeys(segment["original"] for group in selections for segment in group)
    results = {} if cached is None else dict(cached)
    if not results.keys() <= unique.keys():
        raise ValueError("Checkpoint contains unexpected source phrases")
    missing = [text for text in unique if text not in results]
    results.update(translate_spans(
        missing, tokenizer, translator, max_decoding_length=128, on_batch=on_batch
    ))
    output = []
    for row, group in zip(rows, selections):
        previous = row["translated_text"]
        pieces = []
        segments = []
        pos = 0
        for segment in group:
            result = results[segment["original"]]
            pieces.extend([previous[pos:segment["start"]],
                           result["translation"] if result["translation"] is not None
                           else segment["original"]])
            segments.append({**segment, **result})
            pos = segment["end"]
        pieces.append(previous[pos:])
        proposed = "".join(pieces)
        output.append({
            **row, "previous_translated_text": previous, "translated_text": proposed,
            "followup_segments": segments, "remaining_ascii_runs": len(WORD.findall(proposed)),
        })
    return output, len(unique)


def open_checkpoint(path: Path, identity: dict) -> tuple[sqlite3.Connection, dict]:
    is_new = not path.exists()
    if is_new:
        with path.open("x", encoding="utf-8"):
            pass
    connection = sqlite3.connect(str(path))
    if is_new:
        with connection:
            connection.execute("CREATE TABLE metadata (identity TEXT NOT NULL)")
            connection.execute("CREATE TABLE results (text TEXT PRIMARY KEY, status TEXT NOT NULL, translation TEXT)")
            connection.execute("INSERT INTO metadata VALUES (?)", (json.dumps(identity, sort_keys=True),))
    stored = connection.execute("SELECT identity FROM metadata").fetchall()
    if len(stored) != 1 or json.loads(stored[0][0]) != identity:
        connection.close()
        raise ValueError("Translation checkpoint does not match the current inputs")
    cached = {}
    for text, status, translation in connection.execute("SELECT text, status, translation FROM results"):
        if status == "translated_unreviewed":
            if not isinstance(translation, str) or not translation.strip():
                connection.close()
                raise ValueError("Checkpoint contains an invalid translation")
        elif status not in {"pending_empty_output", "pending_truncated_output", "pending_token_limit"} \
                or translation is not None:
            connection.close()
            raise ValueError("Checkpoint contains an invalid result status")
        cached[text] = {"status": status, "translation": translation}
    return connection, cached


def review_html(rows: list[dict], counts: dict) -> str:
    items = []
    for row in rows:
        title = (
            f"{row['passage_id']} — {row['source_key']}, "
            f"pages {row['pdf_page_first']}–{row['pdf_page_last']}"
        )
        changes = "".join(
            "<li><b>Original phrase</b><pre>" + html.escape(segment["original"])
            + "</pre><b>Status: " + html.escape(segment["status"]) + "</b>"
            + ("<pre>" + html.escape(segment["translation"]) + "</pre>"
               if segment["translation"] is not None else " (unchanged)")
            + "</li>"
            for segment in row["followup_segments"]
        )
        items.append(
            "<li><details><summary>" + html.escape(title)
            + f" — {row['remaining_ascii_runs']} remaining ASCII runs</summary><p>Source file: "
            + html.escape(str(row["source_file"])) + "; zero-based row: "
            + html.escape(str(row["source_row"])) + "</p><h3>Full original</h3><pre>"
            + html.escape(row["text"]) + "</pre><h3>Previous proposed text</h3><pre>"
            + html.escape(row["previous_translated_text"]) + "</pre>"
            + "<h3>Current proposed text</h3><pre>" + html.escape(row["translated_text"])
            + "</pre><h3>Follow-up phrase results</h3><ol>" + changes + "</ol></details></li>"
        )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Mixed pilot follow-up translation review</title>"
        "<style>body{font:16px/1.5 system-ui;max-width:1100px;margin:auto;padding:20px}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f7;padding:12px}"
        "li{margin:12px 0}summary{cursor:pointer}</style></head><body>"
        "<h1>Mixed pilot: follow-up translation review</h1>"
        f"<p>{counts['passages']:,} passages; {counts['selected_spans']:,} additional "
        f"selected phrases; {counts['pending_spans']:,} new pending results. "
        "ASCII counts flag text for review; they do not prove text is English.</p>"
        "<p>The conservative pattern requires at least three ASCII words and two "
        "distinct common English markers. It can select OCR noise and miss English. "
        "Short fragments, names and previously pending spans were not automatically "
        "translated by this pass. Machine translations may change meaning and are not "
        "training-ready. This file may contain private information.</p><ol>"
        + "".join(items) + "</ol></body></html>"
    )


def prepare(prior_dir: Path, model_dir: Path, output_dir: Path) -> Path:
    if output_dir.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite: {output_dir}")
    prior = json.loads((prior_dir / "manifest.json").read_text(encoding="utf-8"))
    records = prior_dir / "translations.jsonl"
    records_hash = sha256_file(records)
    if records_hash != prior["outputs"]["translations.jsonl"]["sha256"]:
        raise ValueError("Previous translation records checksum mismatch")
    source = Path(prior["source_file"])
    if sha256_file(source) != prior["source_sha256"]:
        raise ValueError("Mixed pilot checksum mismatch")
    for name, digest in prior["model_files_sha256"].items():
        path = (model_dir / name).resolve()
        if not path.is_relative_to(model_dir.resolve()) or sha256_file(path) != digest:
            raise ValueError(f"Model file checksum mismatch: {name}")
    rows = [json.loads(line) for line in records.read_text(encoding="utf-8").splitlines()]
    if len(rows) != prior["counts"]["passages"]:
        raise ValueError("Previous translation row count mismatch")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir.with_name(output_dir.name + ".progress.sqlite3")
    identity = {
        "previous_records_sha256": records_hash,
        "model_files_sha256": prior["model_files_sha256"],
        "selector_sha256": sha256_file(Path(__file__)),
        "translation_code_sha256": sha256_file(Path(__file__).with_name("translate_history_mixed_pilot.py")),
        "ctranslate2_version": ctranslate2.__version__,
        "max_decoding_length": 128,
    }
    connection, cached = open_checkpoint(checkpoint_path, identity)
    print(f"Checkpoint: {checkpoint_path}; reusable results: {len(cached):,}", flush=True)
    tokenizer = spm.SentencePieceProcessor(model_file=str(model_dir / "model.en-te.spm"))
    translator = ctranslate2.Translator(
        str(model_dir / "ctranslate2-float16"), device="cpu", compute_type="float32",
        inter_threads=1, intra_threads=4,
    )
    def save_batch(batch: dict) -> None:
        with connection:
            connection.executemany(
                "INSERT INTO results (text, status, translation) VALUES (?, ?, ?)",
                [(text, value["status"], value["translation"]) for text, value in batch.items()],
            )

    try:
        rows, unique_count = translate_rows(rows, tokenizer, translator, cached, save_batch)
    finally:
        connection.close()
    if sha256_file(records) != records_hash or sha256_file(source) != prior["source_sha256"]:
        raise RuntimeError("Input changed during follow-up translation")
    for name, digest in prior["model_files_sha256"].items():
        if sha256_file(model_dir / name) != digest:
            raise RuntimeError(f"Model changed during follow-up translation: {name}")
    statuses = Counter(
        segment["status"] for row in rows for segment in row["followup_segments"]
    )
    count = sum(statuses.values())
    counts = {
        "passages": len(rows),
        "passages_with_selected_spans": sum(bool(row["followup_segments"]) for row in rows),
        "selected_spans": count,
        "translated_spans": statuses["translated_unreviewed"],
        "pending_spans": count - statuses["translated_unreviewed"],
        "pending_by_status": {key: value for key, value in statuses.items()
                              if key != "translated_unreviewed"},
        "unique_selected_spans": unique_count,
        "passages_with_remaining_ascii": sum(row["remaining_ascii_runs"] > 0 for row in rows),
        "remaining_ascii_runs": sum(row["remaining_ascii_runs"] for row in rows),
    }

    with tempfile.TemporaryDirectory(
        prefix=output_dir.name + ".building-", dir=output_dir.parent
    ) as temporary:
        staging = Path(temporary)
        result = staging / "translations.jsonl"
        with result.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        preview = staging / "preview.html"
        preview.write_text(review_html(rows, counts), encoding="utf-8")
        manifest = {
            "status": "machine-translation-pending-human-review",
            "training_ready": False,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "previous_records": str(records), "previous_records_sha256": records_hash,
            "source_file": str(source), "source_sha256": prior["source_sha256"],
            "model": prior["model"], "model_revision": prior["model_revision"],
            "model_license": prior["model_license"], "model_url": prior["model_url"],
            "model_files_sha256": prior["model_files_sha256"],
            "engine": f"ctranslate2 {ctranslate2.__version__}; CPU float32",
            "selection": "At least three ASCII words and two distinct common English markers.",
            "max_decoding_length": 128,
            "counts": counts,
            "outputs": {path.name: {"sha256": sha256_file(path)} for path in (result, preview)},
            "limitations": [
                "The selector is not language detection and can miss English or match OCR noise.",
                "Remaining ASCII runs are flagged for review, not classified as English.",
                "Previously pending translations, short fragments and names remain untouched unless part of a selected phrase.",
                "Empty, oversized or potentially truncated outputs are pending and unchanged.",
                "Machine translations can change meaning; human, OCR, rights and privacy reviews remain necessary.",
                "All original and earlier output files remain unchanged; no training was performed.",
            ],
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(output_dir)
    checkpoint_path.unlink()
    print(f"Follow-up review complete: {output_dir}")
    print(f"Selected {count:,}; translated {counts['translated_spans']:,}; "
          f"new pending {counts['pending_spans']:,}; "
          f"passages with remaining ASCII {counts['passages_with_remaining_ascii']:,}.")
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior_dir", type=Path)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    prepare(args.prior_dir, args.model_dir, args.output_dir)
