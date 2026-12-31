from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOTS = [
    Path("E:/huggingface_datasets"),
    Path("E:/kaggale"),
    Path("E:/ndl_resources"),
    Path("E:/NDLI_Telugu"),
    Path("E:/Ramayana_chaganti"),
    Path("E:/Telugu_Ebooks"),
    Path("E:/transcripts"),
]
OUTPUT = Path("E:/TeluguLLM/manifests")


def scan_files() -> list[dict]:
    rows = []
    for root in ROOTS:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            suffix = path.suffix.lower() or "[none]"
            rows.append({
                "root": str(root),
                "path": str(path),
                "relative_path": str(path.relative_to(root)),
                "extension": suffix,
                "bytes": stat.st_size,
                "modified": stat.st_mtime,
                "modified_iso": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                "rights_status": infer_rights_status(path),
            })
    return rows


def infer_rights_status(path: Path) -> str:
    path_text = str(path).lower()
    if "ia_public_licensed_full" in path_text:
        return "public-licensed-directory-check-specific-item"
    if "pustaka_nidhi" in path_text:
        return "rights-unverified"
    if "wikisource" in path_text:
        return "review-wikisource-license-per-item"
    if "huggingface" in path_text:
        return "rights-unverified-review-dataset-card"
    if "kaggale" in path_text:
        return "rights-unverified-review-source-license"
    return "rights-unverified"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = scan_files()

    extension_stats = defaultdict(lambda: {"files": 0, "bytes": 0})
    root_stats = defaultdict(lambda: {"files": 0, "bytes": 0})
    for row in rows:
        extension_stats[row["extension"]]["files"] += 1
        extension_stats[row["extension"]]["bytes"] += row["bytes"]
        root_stats[row["root"]]["files"] += 1
        root_stats[row["root"]]["bytes"] += row["bytes"]

    inventory_csv = OUTPUT / "file_inventory.csv"
    with inventory_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "root", "path", "relative_path", "extension", "bytes",
            "modified", "modified_iso", "rights_status",
        ])
        writer.writeheader()
        writer.writerows(rows)

    with (OUTPUT / "inventory_summary.json").open("w", encoding="utf-8") as handle:
        json.dump({
            "total_files": len(rows),
            "total_bytes": sum(row["bytes"] for row in rows),
            "roots": [
                {
                    "root": root,
                    "files": stats["files"],
                    "bytes": stats["bytes"],
                }
                for root, stats in sorted(root_stats.items())
            ],
            "extensions": [
                {
                    "extension": extension,
                    "files": stats["files"],
                    "bytes": stats["bytes"],
                }
                for extension, stats in sorted(
                    extension_stats.items(),
                    key=lambda item: item[1]["bytes"],
                    reverse=True,
                )
            ],
        }, handle, ensure_ascii=False, indent=2)

    manifests = []
    for root in ROOTS:
        if not root.exists():
            continue
        source_rows = [row for row in rows if row["root"] == str(root)]
        extension_counts = Counter(row["extension"] for row in source_rows)
        manifests.append({
            "dataset_id": root.name.lower().replace(" ", "-"),
            "source_root": str(root),
            "files": len(source_rows),
            "bytes": sum(row["bytes"] for row in source_rows),
            "language": "te",
            "script": ["Telugu"],
            "formats": dict(sorted(extension_counts.items())),
            "rights_status": "unverified",
            "license": None,
            "source_url": None,
            "processing": [],
            "deduplicated": False,
            "nfc_normalization": False,
            "train_split": None,
            "validation_split": None,
            "test_split": None,
            "allowed_stages": [],
            "excluded_stages": [],
        })

    with (OUTPUT / "source_manifests.json").open("w", encoding="utf-8") as handle:
        json.dump(manifests, handle, ensure_ascii=False, indent=2)

    print(f"Created {inventory_csv}")
    print(f"Created {OUTPUT / 'inventory_summary.json'}")
    print(f"Created {OUTPUT / 'source_manifests.json'}")
    print(f"Indexed {len(rows):,} files")


if __name__ == "__main__":
    main()
