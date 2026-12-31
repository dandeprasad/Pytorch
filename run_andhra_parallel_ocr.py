"""Resume tracker roots and process disjoint Andhra PDF batches in parallel."""

import concurrent.futures
import json
import msvcrt
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import ocr_collection_tracker as job
from resume_collection_ocr_four_workers import validated_config


ROOT = Path(r"E:\TeluguLLM\02_extracted\andhra-parallel-ocr")
SOURCE_DB = job.OUTPUT / "andhra_pradesh" / "ocr.sqlite"
BATCH_COUNT = 4


def snapshot_pending(db_path):
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
        db.row_factory = sqlite3.Row
        if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise RuntimeError("Andhra source database failed its integrity check")
        pending = [dict(row) for row in db.execute(
            "SELECT path,sha256,source_urls FROM sources WHERE status='pending' ORDER BY path"
        )]
        deferred = [dict(row) for row in db.execute(
            "SELECT path,status,error,page_count FROM sources "
            "WHERE status IN ('running','error','complete_with_page_errors') ORDER BY path"
        )]
    if not pending or len({row["path"].casefold() for row in pending}) != len(pending):
        raise ValueError("No pending PDFs or duplicate paths in Andhra source database")
    return pending, deferred


def create_ledger(config):
    pending, deferred = snapshot_pending(SOURCE_DB)
    ledger = {
        "status": "review-only",
        "training_ready": False,
        "source_database": str(SOURCE_DB),
        "source_database_sha256_at_split": job.sha256(SOURCE_DB),
        "base_config": config,
        "launcher_sha256": job.sha256(Path(__file__)),
        "batch_count": BATCH_COUNT,
        "pending_count": len(pending),
        "deferred_original_sources": deferred,
        "batches": [
            {"id": number + 1, "sources": pending[number::BATCH_COUNT]}
            for number in range(BATCH_COUNT)
        ],
    }
    all_paths = [row["path"].casefold() for batch in ledger["batches"] for row in batch["sources"]]
    if len(all_paths) != len(pending) or len(set(all_paths)) != len(pending):
        raise ValueError("Batch split is not exhaustive and disjoint")
    return ledger


def prepare_batch(path, batch, config):
    with closing(job.connect(path)) as db, db:
        stored = dict(db.execute("SELECT key,value FROM metadata"))
        expected = json.dumps(config, sort_keys=True, ensure_ascii=False)
        if stored:
            if stored.get("config") != expected:
                raise ValueError(f"{path}: configuration changed")
            actual = {
                row["path"].casefold(): (row["sha256"], row["source_urls"])
                for row in db.execute("SELECT path,sha256,source_urls FROM sources")
            }
            wanted = {
                row["path"].casefold(): (row["sha256"], row["source_urls"])
                for row in batch["sources"]
            }
            if actual != wanted:
                raise ValueError(f"{path}: saved batch membership differs from ledger")
            return
        db.execute("INSERT INTO metadata VALUES (?,?)", ("config", expected))
        db.executemany(
            "INSERT INTO sources VALUES (?,?,?,?,?,?,?)",
            [
                (row["path"], row["sha256"], None, "pending", None, row["source_urls"], job.now())
                for row in batch["sources"]
            ],
        )
        db.commit()


def process_batch(batch, config):
    db_path = ROOT / f"andhra-batch-{batch['id']:02d}.sqlite"
    prepare_batch(db_path, batch, config)
    with closing(job.connect(db_path)) as db, db:
        sources = db.execute(
            "SELECT * FROM sources WHERE status IN ('pending','running') ORDER BY path"
        ).fetchall()
        for source in sources:
            for language, expected in config["models"].items():
                if job.sha256(job.OUTPUT / "tessdata" / f"{language}.traineddata") != expected:
                    raise ValueError(f"OCR {language} model changed during processing")
            job.process_source(db, source, job.OUTPUT / "tessdata")
        check = db.execute("PRAGMA quick_check").fetchone()[0]
        if check != "ok":
            raise RuntimeError(f"{db_path}: integrity check failed: {check}")
        return {
            "batch": batch["id"],
            "database": str(db_path),
            "sources": dict(db.execute("SELECT status,count(*) FROM sources GROUP BY status")),
            "pages": dict(db.execute("SELECT status,count(*) FROM pages GROUP BY status")),
        }


def main():
    if not job.OUTPUT.is_dir() or not SOURCE_DB.is_file():
        raise FileNotFoundError("Existing tracker OCR output or Andhra database is unavailable")
    with (job.OUTPUT / "job.lock").open("a+b") as lock:
        if lock.seek(0, os.SEEK_END) == 0:
            raise RuntimeError("Existing tracker job lock is empty")
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError("Another tracker OCR scheduler is running") from error
        config = validated_config()
        ROOT.mkdir(parents=True, exist_ok=True)
        ledger_path = ROOT / "ledger.json"
        if ledger_path.exists():
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            if ledger["base_config"] != config or ledger["launcher_sha256"] != job.sha256(Path(__file__)):
                raise ValueError("OCR config or parallel launcher changed; refusing to resume")
            if job.sha256(SOURCE_DB) != ledger["source_database_sha256_at_split"]:
                raise ValueError("Original Andhra source database changed after the split")
        else:
            if any(ROOT.iterdir()):
                raise FileExistsError("Parallel output exists without a ledger; inspect before retrying")
            ledger = create_ledger(config)
            temporary = ROOT / "ledger.json.tmp"
            with temporary.open("x", encoding="utf-8") as stream:
                json.dump(ledger, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
            temporary.replace(ledger_path)
        urls = job.source_urls()
        (ROOT / "README.txt").write_text(
            "Four independent Andhra batch databases; review-only and not training-ready.\n"
            "ledger.json defines the disjoint split and identifies deferred original sources.\n"
            "The original Andhra database retains already-completed pages and the stalled PDF.\n"
            "Original Andhra pending records are assigned here; do not restart an older tracker "
            "scheduler, which would duplicate them. This scheduler also resumes civilizational roots.\n"
            "Resume in PowerShell with unchanged scripts and dependencies:\n"
            "$env:PYTHONPATH='E:\\TeluguLLM\\tools\\pdf-extraction-venv\\Lib\\site-packages'; "
            "& 'D:\\Installations\\python.exe' 'C:\\Users\\dande\\Pytorch\\run_andhra_parallel_ocr.py'\n",
            encoding="utf-8",
        )
        print(f"Starting four Andhra batches for {ledger['pending_count']} PDFs; "
              "the prior stalled PDF remains deferred.", flush=True)
        results = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=BATCH_COUNT + 1) as pool:
            futures = {pool.submit(process_batch, batch, config): f"Andhra batch {batch['id']}"
                       for batch in ledger["batches"]}
            futures[pool.submit(job.run_folder, "11_indian_civilizational_roots", config, urls)] = "roots"
            for future in concurrent.futures.as_completed(futures):
                label = futures[future]
                try:
                    result = future.result()
                except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
                    result = {"task": label, "error": f"{type(error).__name__}: {error}"}
                    print(f"TASK ERROR {result}", flush=True)
                results.append(result)
                (ROOT / "completed-tasks.json").write_text(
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
    except (OSError, sqlite3.Error, ValueError, RuntimeError) as error:
        print(f"FATAL: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from error
