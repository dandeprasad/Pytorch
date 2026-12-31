"""Translate English-looking spans in the mixed Telugu History pilot for review."""

from __future__ import annotations

import argparse
import html
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import ctranslate2
import pyarrow.parquet as pq
import sentencepiece as spm

from prepare_sangraha_documents import sha256_file
from translate_history_sample import ENGLISH_SEGMENT


def translate_spans(
    texts: list[str], tokenizer, translator, max_decoding_length: int = 512, on_batch=None
) -> dict:
    spans = {}
    for start in range(0, len(texts), 32):
        batch = texts[start:start + 32]
        valid = []
        for text in batch:
            tokens = tokenizer.encode(text, out_type=str)
            if not tokens or len(tokens) > 256:
                spans[text] = {"status": "pending_token_limit", "translation": None}
            else:
                valid.append((text, tokens))
        results = (
            translator.translate_batch(
                [tokens for _, tokens in valid], beam_size=4, max_decoding_length=max_decoding_length
            ) if valid else []
        )
        if len(results) != len(valid):
            raise RuntimeError("Translation result count differs from the input count")
        for (text, _), result in zip(valid, results):
            hypothesis = result.hypotheses[0] if result.hypotheses else []
            if not hypothesis:
                spans[text] = {"status": "pending_empty_output", "translation": None}
                continue
            if len(hypothesis) >= max_decoding_length:
                spans[text] = {"status": "pending_truncated_output", "translation": None}
                continue
            translation = tokenizer.decode(hypothesis)
            if not translation.strip():
                spans[text] = {"status": "pending_empty_output", "translation": None}
                continue
            spans[text] = {"status": "translated_unreviewed", "translation": translation}
        if on_batch is not None:
            on_batch({text: spans[text] for text in batch})
        if (start // 32) % 20 == 0:
            print(f"Processed {min(start + 32, len(texts)):,} / {len(texts):,} unique spans",
                  flush=True)
    return spans


def translate_rows(rows: list[dict], tokenizer, translator) -> tuple[list[dict], int]:
    unique = {}
    for row in rows:
        if row["script"] != "mixed" or not isinstance(row["text"], str):
            raise ValueError("Expected mixed-labeled passages with text")
        if "translated_text" in row or "translation_segments" in row:
            raise ValueError("Input already contains translation fields")
        for match in ENGLISH_SEGMENT.finditer(row["text"]):
            unique.setdefault(match.group(), None)

    texts = list(unique)
    spans = translate_spans(texts, tokenizer, translator)

    translated = []
    for row in rows:
        pieces = []
        segments = []
        position = 0
        for match in ENGLISH_SEGMENT.finditer(row["text"]):
            result = spans[match.group()]
            if result is None:
                raise RuntimeError("Missing result for selected span")
            translation = result["translation"]
            pieces.extend([
                row["text"][position:match.start()],
                translation if translation is not None else match.group(),
            ])
            segments.append({
                "start": match.start(), "end": match.end(),
                "original": match.group(), **result,
            })
            position = match.end()
        pieces.append(row["text"][position:])
        translated.append({
            **row, "translated_text": "".join(pieces), "translation_segments": segments,
        })
    return translated, len(texts)


def review_html(rows: list[dict], segment_count: int) -> str:
    items = []
    for row in rows:
        title = (
            f"{row['passage_id']} — {row['source_key']}, "
            f"pages {row['pdf_page_first']}–{row['pdf_page_last']}"
        )
        segments = "".join(
            "<li><b>Original span</b><pre>" + html.escape(segment["original"])
            + "</pre><b>Status: " + html.escape(segment["status"]) + "</b>"
            + ("<pre>" + html.escape(segment["translation"]) + "</pre>"
               if segment["translation"] is not None else " (original left unchanged)")
            + "</li>"
            for segment in row["translation_segments"]
        )
        items.append(
            "<li><details><summary>" + html.escape(title) + " — "
            + str(len(row["translation_segments"])) + " span(s)</summary><p>Source file: "
            + html.escape(str(row["source_file"])) + "; zero-based row: "
            + html.escape(str(row["source_row"])) + "</p><h3>Full original</h3><pre>"
            + html.escape(row["text"]) + "</pre><h3>Proposed text for review</h3><pre>"
            + html.escape(row["translated_text"]) + "</pre><h3>Translated spans</h3><ol>"
            + segments + "</ol></details></li>"
        )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Mixed Telugu History translation review</title>"
        "<style>body{font:16px/1.5 system-ui;max-width:1100px;margin:auto;padding:20px}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f7;padding:12px}"
        "li{margin:12px 0}summary{cursor:pointer}</style></head><body>"
        "<h1>Mixed pilot: translation review</h1>"
        f"<p>{len(rows):,} passages; {segment_count:,} selected spans. "
        "The selector finds English-looking character patterns, not verified English; "
        "it may select OCR noise and miss English. Translations can change meaning.</p>"
        "<p>Open each item to see its complete original, proposed text, and individual "
        "span results. Unmatched and pending spans are unchanged. This is not training-ready, does "
        "not record review decisions, and may contain private information.</p><ol>"
        + "".join(items) + "</ol></body></html>"
    )


def prepare(pilot_dir: Path, sample_dir: Path, model_dir: Path, output_dir: Path) -> Path:
    if output_dir.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite: {output_dir}")
    prior = json.loads((pilot_dir / "manifest.json").read_text(encoding="utf-8"))
    sample = json.loads((sample_dir / "manifest.json").read_text(encoding="utf-8"))
    entry = prior["outputs"]["mixed"]
    if Path(entry["file"]).name != entry["file"]:
        raise ValueError("Invalid mixed pilot filename")
    source = pilot_dir / entry["file"]
    source_hash = sha256_file(source)
    if source_hash != entry["sha256"] or source_hash != sample["source_sha256"]:
        raise ValueError("Mixed pilot checksum mismatch")
    model_file = model_dir / "ctranslate2-float16" / "model.bin"
    tokenizer_file = model_dir / "model.en-te.spm"
    if sha256_file(model_file) != sample["converted_weights_sha256"]:
        raise ValueError("Converted model checksum mismatch")
    if sha256_file(tokenizer_file) != sample["tokenizer_sha256"]:
        raise ValueError("Tokenizer checksum mismatch")
    model_files = {
        str(path.relative_to(model_dir)): sha256_file(path)
        for path in (model_file, tokenizer_file,
                     model_file.parent / "config.json",
                     model_file.parent / "shared_vocabulary.json")
    }
    table = pq.read_table(source)
    if table.num_rows != prior["counts"]["mixed_pending_translation_rows"]:
        raise ValueError("Mixed pilot row count does not match the manifest")
    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_file))
    translator = ctranslate2.Translator(
        str(model_file.parent), device="cpu", compute_type="float32",
        inter_threads=1, intra_threads=4,
    )
    rows, unique_count = translate_rows(table.to_pylist(), tokenizer, translator)
    if sha256_file(source) != source_hash:
        raise RuntimeError("Mixed pilot changed during translation")
    for name, digest in model_files.items():
        if sha256_file(model_dir / name) != digest:
            raise RuntimeError(f"Translation model file changed during inference: {name}")
    segment_count = sum(len(row["translation_segments"]) for row in rows)
    passages_with_spans = sum(bool(row["translation_segments"]) for row in rows)
    translated_count = sum(
        segment["status"] == "translated_unreviewed"
        for row in rows for segment in row["translation_segments"]
    )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=output_dir.name + ".building-", dir=output_dir.parent
    ) as temporary:
        staging = Path(temporary)
        records = staging / "translations.jsonl"
        with records.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        preview = staging / "preview.html"
        preview.write_text(review_html(rows, segment_count), encoding="utf-8")
        manifest = {
            "status": "machine-translation-pending-human-review",
            "training_ready": False,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_file": str(source),
            "source_sha256": source_hash,
            "model": sample["model"],
            "model_revision": sample["model_revision"],
            "model_license": sample["model_license"],
            "model_url": sample["model_url"],
            "model_files_sha256": model_files,
            "engine": f"ctranslate2 {ctranslate2.__version__}; CPU float32",
            "counts": {
                "passages": len(rows), "passages_with_selected_spans": passages_with_spans,
                "passages_without_selected_spans": len(rows) - passages_with_spans,
                "selected_spans": segment_count, "translated_spans": translated_count,
                "pending_spans": segment_count - translated_count,
                "unique_selected_spans": unique_count,
            },
            "outputs": {
                path.name: {"sha256": sha256_file(path)} for path in (records, preview)
            },
            "limitations": [
                "The English-looking pattern is not language detection and can match OCR noise.",
                "Unmatched English and other languages remain unchanged.",
                "Empty, oversized or potentially truncated outputs are marked pending and left unchanged.",
                "Machine translations can omit or change meaning and require human review.",
                "Original mixed passages and the filtered Telugu candidate are unchanged.",
                "No translations were added to training data.",
            ],
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(output_dir)
    print(f"Translation review complete: {output_dir}")
    print(f"Passages: {len(rows):,}; selected spans: {segment_count:,}; "
          f"translated: {translated_count:,}; pending: {segment_count - translated_count:,}")
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot_dir", type=Path)
    parser.add_argument("sample_dir", type=Path)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    prepare(args.pilot_dir, args.sample_dir, args.model_dir, args.output_dir)
