"""Translate selected English segments from mixed Telugu History passages."""

from __future__ import annotations

import argparse
import html
import json
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import ctranslate2
import pyarrow.parquet as pq
import sentencepiece as spm

from prepare_sangraha_documents import sha256_file


ENGLISH_SEGMENT = re.compile(r"""[A-Za-z][A-Za-z ,;:\-'"]{50,}[.!?]""")


def select_segments(input_file: Path, passage_ids: list[str]) -> list[dict]:
    if not passage_ids or len(set(passage_ids)) != len(passage_ids):
        raise ValueError("Provide one or more distinct passage IDs")
    selected = {}
    source = pq.ParquetFile(input_file)
    for batch in source.iter_batches(batch_size=1024):
        for row in batch.to_pylist():
            passage_id = row["passage_id"]
            if passage_id not in passage_ids:
                continue
            if passage_id in selected:
                raise ValueError(f"Passage ID occurs more than once: {passage_id}")
            if row["script"] != "mixed" or not isinstance(row["text"], str):
                raise ValueError(f"Not a mixed passage with text: {passage_id}")
            match = ENGLISH_SEGMENT.search(row["text"])
            if match is None:
                raise ValueError(f"No suitable English segment found in {passage_id}")
            selected[passage_id] = {
                **row,
                "segment_start": match.start(),
                "segment_end": match.end(),
                "english_segment": match.group(),
            }
    missing = set(passage_ids) - set(selected)
    if missing:
        raise ValueError(f"Passage IDs not found: {sorted(missing)}")
    return [selected[passage_id] for passage_id in passage_ids]


def review_html(rows: list[dict]) -> str:
    items = "".join(
        "<li><h2>"
        + html.escape(row["passage_id"])
        + "</h2><p>Source: "
        + html.escape(str(row["source_key"]))
        + ", pages "
        + html.escape(str(row["pdf_page_first"]))
        + "–"
        + html.escape(str(row["pdf_page_last"]))
        + "</p><h3>Selected English segment</h3><pre>"
        + html.escape(row["english_segment"])
        + "</pre><h3>Machine translation for review</h3><pre>"
        + html.escape(row["translation"])
        + "</pre><details><summary>Full original passage</summary><pre>"
        + html.escape(row["text"])
        + "</pre></details></li>"
        for row in rows
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Telugu History translation sample</title>"
        "<style>body{font:16px/1.5 system-ui;max-width:1000px;margin:auto;padding:20px}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f7;padding:12px}"
        "li{margin:20px 0}</style></head><body>"
        "<h1>English-to-Telugu translation sample</h1>"
        "<p>Machine translations are unverified. Only selected English segments were "
        "translated; existing Telugu and full original passages are unchanged. "
        "Do not use these results for training without review.</p>"
        f"<ol>{items}</ol></body></html>"
    )


def prepare(pilot_dir: Path, model_dir: Path, output_dir: Path, ids: list[str]) -> Path:
    if output_dir.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite: {output_dir}")
    manifest = json.loads((pilot_dir / "manifest.json").read_text(encoding="utf-8"))
    item = manifest["outputs"]["mixed"]
    if Path(item["file"]).name != item["file"]:
        raise ValueError("Invalid mixed-pilot filename")
    source = pilot_dir / item["file"]
    input_hash = sha256_file(source)
    if input_hash != item["sha256"]:
        raise ValueError(f"Mixed pilot checksum mismatch: {source}")
    rows = select_segments(source, ids)

    tokenizer_file = model_dir / "model.en-te.spm"
    model_file = model_dir / "ctranslate2-float16" / "model.bin"
    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_file))
    translator = ctranslate2.Translator(
        str(model_file.parent), device="cpu", compute_type="float32",
        inter_threads=1, intra_threads=4,
    )
    tokenized = [tokenizer.encode(row["english_segment"], out_type=str) for row in rows]
    if any(len(tokens) > 256 for tokens in tokenized):
        raise ValueError("A selected segment exceeds the sample token limit")
    results = translator.translate_batch(tokenized, beam_size=4, max_decoding_length=512)
    if len(results) != len(rows):
        raise RuntimeError("Translation result count differs from the selected input count")
    for row, result in zip(rows, results):
        hypothesis = result.hypotheses[0]
        if not hypothesis or len(hypothesis) >= 512:
            raise RuntimeError(f"Empty or potentially truncated translation: {row['passage_id']}")
        row["translation"] = tokenizer.decode(hypothesis)
        if not row["translation"].strip():
            raise RuntimeError(f"Empty translation: {row['passage_id']}")
    if sha256_file(source) != input_hash:
        raise RuntimeError("Mixed pilot changed during translation")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output_dir.name + ".building-", dir=output_dir.parent))
    (staging / "samples.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (staging / "preview.html").write_text(review_html(rows), encoding="utf-8")
    report = {
        "status": "machine-translation-sample-pending-human-review",
        "training_ready": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_file": str(source),
        "source_sha256": input_hash,
        "model": "HPLT/translate-en-te-v2.0-hplt_opus",
        "model_revision": "134ed991cc2ac17a7df363f5953c2437ba232b29",
        "model_license": "CC-BY-4.0",
        "model_url": "https://huggingface.co/HPLT/translate-en-te-v2.0-hplt_opus",
        "original_weights_sha256": sha256_file(model_dir / "model.npz.best-chrf.npz"),
        "converted_weights_sha256": sha256_file(model_file),
        "tokenizer_sha256": sha256_file(tokenizer_file),
        "engine": f"ctranslate2 {ctranslate2.__version__}; CPU float32",
        "translation_count": len(rows),
        "selection": "One manually reviewed English-looking segment per selected mixed passage.",
        "limitations": [
            "Translations are unreviewed and may omit or change meaning.",
            "Only selected English segments were translated; other languages remain unchanged.",
            "No original or candidate passages were modified and no translations were applied to training data.",
        ],
    }
    (staging / "manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    staging.rename(output_dir)
    print(f"Translation review sample complete: {output_dir}", flush=True)
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot_dir", type=Path)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("passage_ids", nargs="+")
    args = parser.parse_args()
    prepare(args.pilot_dir, args.model_dir, args.output_dir, args.passage_ids)
