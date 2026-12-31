"""Compare MADLAD translations with the existing Telugu History sample."""

from __future__ import annotations

import argparse
import html
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import ctranslate2
import sentencepiece as spm

from prepare_sangraha_documents import sha256_file
from translate_history_sample import select_segments


def load_samples(sample_dir: Path) -> tuple[list[dict], dict]:
    report = json.loads((sample_dir / "manifest.json").read_text(encoding="utf-8"))
    rows = json.loads((sample_dir / "samples.json").read_text(encoding="utf-8"))
    source = Path(report["source_file"])
    if sha256_file(source) != report["source_sha256"]:
        raise ValueError(f"Original mixed pilot checksum mismatch: {source}")
    expected = select_segments(source, [row["passage_id"] for row in rows])
    if len(rows) != report["translation_count"]:
        raise ValueError("Previous translation sample count does not match its manifest")
    for row, original in zip(rows, expected):
        if any(row.get(key) != value for key, value in original.items()):
            raise ValueError(f"Previous sample differs from its original: {row['passage_id']}")
        if not isinstance(row.get("translation"), str) or not row["translation"]:
            raise ValueError(f"Missing prior translation: {row['passage_id']}")
    return rows, report


def review_html(rows: list[dict]) -> str:
    items = "".join(
        "<li><h2>" + html.escape(row["passage_id"]) + "</h2><p>Source: "
        + html.escape(str(row["source_key"])) + ", pages "
        + html.escape(str(row["pdf_page_first"])) + "–"
        + html.escape(str(row["pdf_page_last"])) + "</p>"
        + "<h3>English segment</h3><pre>" + html.escape(row["english_segment"])
        + "</pre><h3>HPLT translation</h3><pre>" + html.escape(row["translation"])
        + "</pre><h3>MADLAD-400 translation</h3><pre>"
        + html.escape(row["madlad_translation"])
        + "</pre><details><summary>Full original passage</summary><pre>"
        + html.escape(row["text"]) + "</pre></details></li>"
        for row in rows
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Telugu History translation comparison</title>"
        "<style>body{font:16px/1.5 system-ui;max-width:1000px;margin:auto;padding:20px}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f7;padding:12px}"
        "li{margin:20px 0}</style></head><body>"
        "<h1>English-to-Telugu translation comparison</h1>"
        "<p>These machine translations require human review. Only selected English "
        "segments were translated; original passages remain unchanged. No translation "
        "has been added to training data.</p>"
        f"<ol>{items}</ol></body></html>"
    )


def prepare(sample_dir: Path, model_dir: Path, output_dir: Path) -> Path:
    if output_dir.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite: {output_dir}")
    rows, prior_report = load_samples(sample_dir)
    if not rows:
        raise ValueError("No previous sample rows to compare")
    model_manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    for item in model_manifest["files"]:
        name = item["name"]
        if Path(name).name != name:
            raise ValueError(f"Invalid model filename: {name}")
        path = model_dir / name
        if path.stat().st_size != item["size"] or sha256_file(path) != item["sha256"]:
            raise ValueError(f"Model verification failed: {path}")

    tokenizer = spm.SentencePieceProcessor(model_file=str(model_dir / "spiece.model"))
    if tokenizer.piece_to_id("<2te>") == tokenizer.unk_id():
        raise ValueError("Model tokenizer does not contain the Telugu target token")
    translator = ctranslate2.Translator(
        str(model_dir), device="cpu", compute_type="int8",
        inter_threads=1, intra_threads=4,
    )
    tokens = [
        tokenizer.encode("<2te> " + row["english_segment"], out_type=str) + ["</s>"]
        for row in rows
    ]
    if any(len(item) > 256 for item in tokens):
        raise ValueError("A selected segment exceeds the sample token limit")
    results = translator.translate_batch(tokens, beam_size=4, max_decoding_length=512)
    if len(results) != len(rows):
        raise RuntimeError("Translation result count differs from the selected input count")
    for row, result in zip(rows, results):
        hypothesis = result.hypotheses[0]
        if not hypothesis or len(hypothesis) >= 512:
            raise RuntimeError(f"Empty or potentially truncated translation: {row['passage_id']}")
        row["madlad_translation"] = tokenizer.decode(
            [token for token in hypothesis if token not in ("</s>", "<pad>")]
        )
        if not row["madlad_translation"].strip():
            raise RuntimeError(f"Empty translation: {row['passage_id']}")
    if sha256_file(Path(prior_report["source_file"])) != prior_report["source_sha256"]:
        raise RuntimeError("Mixed pilot changed during translation")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output_dir.name + ".building-", dir=output_dir.parent))
    (staging / "samples.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (staging / "preview.html").write_text(review_html(rows), encoding="utf-8")
    report = {
        "status": "machine-translation-comparison-pending-human-review",
        "training_ready": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_file": prior_report["source_file"],
        "source_sha256": prior_report["source_sha256"],
        "previous_sample": str(sample_dir / "samples.json"),
        "previous_sample_sha256": sha256_file(sample_dir / "samples.json"),
        "model": "Zoowr/madlad400-3b-mt-ct2-int8",
        "model_revision": "dc87a252892a42d835675f68543d574709d1d8f1",
        "base_model": "google/madlad400-3b-mt",
        "base_model_revision": "fa184c675da0b5c9e1c8694fccd4e12e2d422094",
        "model_license": "Apache-2.0",
        "model_sha256": sha256_file(model_dir / "model.bin"),
        "tokenizer_sha256": sha256_file(model_dir / "spiece.model"),
        "engine": f"ctranslate2 {ctranslate2.__version__}; CPU int8",
        "translation_count": len(rows),
        "limitations": [
            "All translations are unreviewed and may omit or change meaning.",
            "Only selected English segments were translated; other languages remain unchanged.",
            "No original or candidate passages were modified and no translations were applied to training data.",
        ],
    }
    (staging / "manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    staging.rename(output_dir)
    print(f"Translation comparison complete: {output_dir}", flush=True)
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample_dir", type=Path)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    prepare(args.sample_dir, args.model_dir, args.output_dir)
