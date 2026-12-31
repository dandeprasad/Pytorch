"""Record the decision to skip all Telugu History passages set aside for review."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from create_history_pending_review import load_pending


def record_skip(screened_dir: Path, output: Path, expected_count: int) -> int:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    rows, manifest_hash = load_pending(screened_dir)
    if len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} pending passages, found {len(rows)}")
    data = {
        "version": 1,
        "manifest_sha256": manifest_hash,
        "decisions": [
            {
                "source_file": row["source_file"],
                "source_row": row["source_row"],
                "passage_id": str(row["passage_id"]),
                "decision": "skip",
                "notes": "",
            }
            for row in rows
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as temp:
        staging = Path(temp) / output.name
        staging.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    print(f"Recorded {len(rows)} skip decisions: {output}")
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screened_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("expected_count", type=int)
    args = parser.parse_args()
    record_skip(args.screened_dir, args.output, args.expected_count)
