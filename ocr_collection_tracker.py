"""Parallel, resumable per-folder OCR for collection-tracker PDFs."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import msvcrt
import os
import shutil
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pymupdf


SOURCE = Path(r"E:\TeluguLLM\08_collection_tracker")
OUTPUT = Path(r"E:\TeluguLLM\02_extracted\collection-tracker-parallel-ocr")
TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
MODEL_SOURCES = {
    "tel": Path(r"E:\TeluguLLM\tools\tesseract-telugu\tessdata\tel.traineddata"),
    "eng": Path(r"C:\Program Files\Tesseract-OCR\tessdata\eng.traineddata"),
}
FOLDERS = (
    "02_education", "03_science_technology", "04_government_civic", "06_health",
    "11_indian_civilizational_roots", "andhra_pradesh", "telangana",
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover(folder: Path) -> list[Path]:
    result = []
    def report(error: OSError) -> None:
        raise error
    for base, directories, files in os.walk(folder, onerror=report, followlinks=False):
        directories[:] = sorted(d for d in directories if d != ".git")
        for name in sorted(files):
            path = Path(base) / name
            if path.suffix.lower() == ".pdf" and not path.is_symlink():
                result.append(path)
    return result


def needs_ocr(page: pymupdf.Page, native_text: str) -> bool:
    if not native_text.strip():
        return True
    area = page.rect.width * page.rect.height
    if area <= 0:
        raise ValueError("Invalid page dimensions")
    for image in page.get_image_info():
        bbox = pymupdf.Rect(image["bbox"]) & page.rect
        if not bbox.is_empty and bbox.width * bbox.height >= area * 0.5:
            return True
    return False


def ocr_page(page: pymupdf.Page, tessdata: Path) -> tuple[str, str, str]:
    if page.rect.width <= 0:
        raise ValueError("Invalid page width")
    scale = 1800 / page.rect.width
    if page.rect.height * scale > 7200:
        raise ValueError("Page exceeds render height safety limit")
    image = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).tobytes("png")
    environment = os.environ.copy()
    environment["OMP_THREAD_LIMIT"] = "2"
    result = subprocess.run(
        [str(TESSERACT), "stdin", "stdout", "--tessdata-dir", str(tessdata),
         "-l", "tel+eng", "--psm", "3"],
        input=image, capture_output=True, timeout=180, env=environment,
    )
    stderr = result.stderr.decode("utf-8", errors="replace").strip()
    if result.returncode:
        raise RuntimeError(f"Tesseract exited {result.returncode}: {stderr}")
    return result.stdout.decode("utf-8"), hashlib.sha256(image).hexdigest(), stderr


def connect(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS sources (
          path TEXT PRIMARY KEY, sha256 TEXT NOT NULL, page_count INTEGER,
          status TEXT NOT NULL, error TEXT, source_urls TEXT NOT NULL,
          updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS pages (
          source_path TEXT NOT NULL, page_number INTEGER NOT NULL,
          status TEXT NOT NULL, native_text TEXT, ocr_text TEXT,
          native_sha256 TEXT, ocr_sha256 TEXT, image_sha256 TEXT,
          ocr_stderr TEXT, error TEXT, completed_at TEXT NOT NULL,
          PRIMARY KEY(source_path,page_number)
        );
        """
    )
    return db


def prepare_database(db: sqlite3.Connection, folder: str, config: dict, files: list[Path],
                     urls: dict[str, list[str]]) -> None:
    stored = dict(db.execute("SELECT key,value FROM metadata"))
    expected = json.dumps(config, sort_keys=True, ensure_ascii=False)
    if stored:
        if stored.get("config") != expected:
            raise ValueError(f"{folder}: configuration changed; refusing to resume")
        return
    db.execute("INSERT INTO metadata VALUES (?,?)", ("config", expected))
    for path in files:
        db.execute(
            "INSERT INTO sources VALUES (?,?,?,?,?,?,?)",
            (str(path), sha256(path), None, "pending", None,
             json.dumps(urls.get(str(path).casefold(), []), ensure_ascii=False), now()),
        )
    db.commit()


def process_source(db: sqlite3.Connection, source: sqlite3.Row, tessdata: Path) -> None:
    path = Path(source["path"])
    db.execute("UPDATE sources SET status='running',error=NULL,updated_at=? WHERE path=?",
               (now(), str(path)))
    db.commit()
    try:
        if sha256(path) != source["sha256"]:
            raise ValueError("Source checksum differs from the saved input snapshot")
        with pymupdf.open(path) as document:
            if document.needs_pass:
                raise ValueError("PDF is password protected")
            page_count = len(document)
            if page_count == 0:
                raise ValueError("PDF has zero pages")
            db.execute("UPDATE sources SET page_count=? WHERE path=?", (page_count, str(path)))
            db.commit()
            done = {r[0] for r in db.execute(
                "SELECT page_number FROM pages WHERE source_path=?", (str(path),)
            )}
            for number in range(1, page_count + 1):
                if number in done:
                    continue
                native = ocr_text = image_hash = stderr = error = None
                try:
                    page = document[number - 1]
                    native = page.get_text()
                    if needs_ocr(page, native):
                        ocr_text, image_hash, stderr = ocr_page(page, tessdata)
                        status = "ocr" if ocr_text.strip() else "ocr_empty"
                    else:
                        status = "native_text"
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                    status = "error"
                    error = f"{type(exc).__name__}: {exc}"
                    print(f"PAGE ERROR {path} page {number}: {error}", flush=True)
                native_hash = hashlib.sha256(native.encode("utf-8")).hexdigest() if native is not None else None
                text_hash = hashlib.sha256(ocr_text.encode("utf-8")).hexdigest() if ocr_text is not None else None
                db.execute(
                    "INSERT INTO pages VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (str(path), number, status, native, ocr_text, native_hash, text_hash,
                     image_hash, stderr, error, now()),
                )
                db.commit()
        if sha256(path) != source["sha256"]:
            raise ValueError("Source changed during processing; its output requires review")
        errors = db.execute(
            "SELECT count(*) FROM pages WHERE source_path=? AND status='error'", (str(path),)
        ).fetchone()[0]
        status = "complete_with_page_errors" if errors else "complete"
        error = f"{errors} page(s) failed" if errors else None
    except (OSError, ValueError, RuntimeError, pymupdf.FileDataError) as exc:
        status, error = "error", f"{type(exc).__name__}: {exc}"
        print(f"SOURCE ERROR {path}: {error}", flush=True)
    db.execute("UPDATE sources SET status=?,error=?,updated_at=? WHERE path=?",
               (status, error, now(), str(path)))
    db.commit()
    print(f"{status}: {path}", flush=True)


def run_folder(folder: str, config: dict, urls: dict[str, list[str]]) -> dict:
    folder_dir = OUTPUT / folder
    folder_dir.mkdir(exist_ok=True)
    db_path = folder_dir / "ocr.sqlite"
    with connect(db_path) as db:
        prepare_database(db, folder, config, discover(SOURCE / folder), urls)
        pending = db.execute("SELECT * FROM sources WHERE status IN ('pending','running') ORDER BY path").fetchall()
        for source in pending:
            for language, expected in config["models"].items():
                if sha256(OUTPUT / "tessdata" / f"{language}.traineddata") != expected:
                    raise ValueError(f"OCR {language} model changed during the job")
            process_source(db, source, OUTPUT / "tessdata")
        integrity = db.execute("PRAGMA quick_check").fetchone()[0]
        if integrity != "ok":
            raise RuntimeError(f"{folder}: database integrity failed: {integrity}")
        return {
            "folder": folder, "database": str(db_path),
            "sources": dict(db.execute("SELECT status,count(*) FROM sources GROUP BY status")),
            "pages": dict(db.execute("SELECT status,count(*) FROM pages GROUP BY status")),
        }


def source_urls() -> dict[str, list[str]]:
    manifest = SOURCE / "district_crawl_manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    urls: dict[str, list[str]] = {}
    for asset in data["assets"]:
        path = asset.get("output_path", "")
        if path:
            entry = urls.setdefault(path.casefold(), [])
            for key in ("url", "page_url"):
                value = asset.get(key)
                if value and value not in entry:
                    entry.append(value)
    return urls


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Output already exists; use --resume rather than overwrite")
    OUTPUT.mkdir(parents=True)
    return start(resume=False)


def start(resume: bool) -> int:
    if not OUTPUT.is_dir():
        raise FileNotFoundError("Output directory missing")
    lock_path = OUTPUT / "job.lock"
    with lock_path.open("a+b") as lock:
        if lock.seek(0, os.SEEK_END) == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        tessdata = OUTPUT / "tessdata"
        if not resume:
            tessdata.mkdir()
            for language, source in MODEL_SOURCES.items():
                destination = tessdata / f"{language}.traineddata"
                with source.open("rb") as src, destination.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                if sha256(destination) != sha256(source):
                    raise ValueError(f"Copied {language} model checksum mismatch")
        version = subprocess.run(
            [str(TESSERACT), "--version"], capture_output=True, check=True
        ).stdout.decode("utf-8").splitlines()[0]
        config = {
            "source_root": str(SOURCE), "rights_status": "item and jurisdiction review pending",
            "training_ready": False, "language": "tel+eng", "page_segmentation": 3,
            "ocr_policy": "OCR textless pages or pages with images covering at least 50% of page; preserve native text",
            "tesseract": version, "tesseract_sha256": sha256(TESSERACT),
            "pymupdf_version": pymupdf.VersionBind,
            "script_sha256": sha256(Path(__file__)),
            "models": {language: sha256(tessdata / f"{language}.traineddata") for language in MODEL_SOURCES},
            "district_manifest": str(SOURCE / "district_crawl_manifest.json"),
            "district_manifest_sha256": sha256(SOURCE / "district_crawl_manifest.json"),
        }
        config_path = OUTPUT / "config.json"
        if resume:
            if json.loads(config_path.read_text(encoding="utf-8")) != config:
                raise ValueError("Run configuration changed; refusing to resume")
        else:
            config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            (OUTPUT / "README.txt").write_text(
                "Review-only local OCR; item-level rights and privacy review remain pending.\n"
                "Each category has its own ocr.sqlite; sources and pages tables retain provenance.\n"
                "Pages contain native text when present and OCR text for scanned/textless pages.\n"
                "A text layer is not proof of correct extraction; review page images and text.\n"
                "Resume using the same script and dependencies with --resume.\n",
                encoding="utf-8",
            )
        urls = source_urls()
        results = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
            futures = {pool.submit(run_folder, folder, config, urls): folder for folder in FOLDERS}
            for future in concurrent.futures.as_completed(futures):
                folder = futures[future]
                try:
                    result = future.result()
                except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
                    result = {"folder": folder, "error": f"{type(exc).__name__}: {exc}"}
                    print(f"FOLDER ERROR {result}", flush=True)
                results.append(result)
                (OUTPUT / "completed-folders.json").write_text(
                    json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
        return 1 if any("error" in result or any(
            status in result.get("sources", {}) for status in ("error", "complete_with_page_errors")
        ) for result in results) else 0


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--resume"]:
            raise SystemExit(start(resume=True))
        if sys.argv[1:]:
            raise ValueError("Only --resume is supported")
        raise SystemExit(main())
    except (OSError, sqlite3.Error, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"FATAL: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from error
