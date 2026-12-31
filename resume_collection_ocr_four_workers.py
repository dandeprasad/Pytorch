"""Resume the collection OCR job with four independent folder workers."""

import concurrent.futures
import json
import msvcrt
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pymupdf

import ocr_collection_tracker as job


def validated_config():
    config = json.loads((job.OUTPUT / "config.json").read_text(encoding="utf-8"))
    version = subprocess.run(
        [str(job.TESSERACT), "--version"], capture_output=True, check=True
    ).stdout.decode("utf-8").splitlines()[0]
    actual = {
        "source_root": str(job.SOURCE),
        "rights_status": "item and jurisdiction review pending",
        "training_ready": False,
        "language": "tel+eng",
        "page_segmentation": 3,
        "ocr_policy": "OCR textless pages or pages with images covering at least 50% of page; preserve native text",
        "tesseract": version,
        "tesseract_sha256": job.sha256(job.TESSERACT),
        "pymupdf_version": pymupdf.VersionBind,
        "script_sha256": job.sha256(Path(job.__file__)),
        "models": {
            language: job.sha256(job.OUTPUT / "tessdata" / f"{language}.traineddata")
            for language in job.MODEL_SOURCES
        },
        "district_manifest": str(job.SOURCE / "district_crawl_manifest.json"),
        "district_manifest_sha256": job.sha256(job.SOURCE / "district_crawl_manifest.json"),
    }
    if config != actual:
        raise ValueError("Existing OCR configuration or inputs changed; refusing to resume")
    return config


def main():
    if not job.OUTPUT.is_dir():
        raise FileNotFoundError("Collection OCR output directory is missing")
    parallel_ledger = job.OUTPUT.parent / "andhra-parallel-ocr" / "ledger.json"
    if parallel_ledger.exists():
        raise RuntimeError(
            "Andhra PDFs were split into parallel batches; resume run_andhra_parallel_ocr.py instead"
        )
    with (job.OUTPUT / "job.lock").open("a+b") as lock:
        if lock.seek(0, os.SEEK_END) == 0:
            raise RuntimeError("Existing OCR job lock is empty")
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError("Another collection OCR scheduler is running") from error
        config = validated_config()
        for path in job.OUTPUT.glob("*\\ocr.sqlite"):
            with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=30) as db:
                check = db.execute("PRAGMA quick_check").fetchone()[0]
                if check != "ok":
                    raise RuntimeError(f"Database integrity failed for {path}: {check}")
        urls = job.source_urls()
        completed_path = job.OUTPUT / "completed-folders.json"
        results = []
        print("Resuming collection OCR with four folder workers.", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(job.run_folder, folder, config, urls): folder for folder in job.FOLDERS}
            for future in concurrent.futures.as_completed(futures):
                folder = futures[future]
                try:
                    result = future.result()
                except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
                    result = {"folder": folder, "error": f"{type(error).__name__}: {error}"}
                    print(f"FOLDER ERROR {result}", flush=True)
                results.append(result)
                completed_path.write_text(
                    json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
        return 1 if any(
            "error" in result or any(
                status in result.get("sources", {}) for status in ("error", "complete_with_page_errors")
            ) for result in results
        ) else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, sqlite3.Error, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"FATAL: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from error
