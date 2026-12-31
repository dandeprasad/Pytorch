"""Inventory local ClimbMix shard references without copying or changing data."""

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from prepare_indiccorpv2_candidate import sha256_file, write_json


SOURCE = Path(r"E:\TeluguLLM\01_raw\text\english\climbex_data")
OUTPUT = Path(r"E:\TeluguLLM\04_splits\testing-only\climbmix-references-2026-12-31")
TRAIN_SHARDS = 6542


def scan(source, train_shards):
    if train_shards < 1:
        raise ValueError("At least one training shard is required")
    expected = [f"shard_{index:05d}.parquet" for index in range(train_shards + 1)]
    actual = sorted(path.name for path in source.glob("*.parquet") if path.is_file())
    if actual != expected:
        missing, extra = sorted(set(expected) - set(actual)), sorted(set(actual) - set(expected))
        raise ValueError(f"Shard inventory mismatch; missing={missing[:10]}, extra={extra[:10]}")
    files = []
    for index, name in enumerate(expected):
        path = source / name
        before = path.stat()
        parquet = pq.ParquetFile(path)
        try:
            schema = parquet.schema_arrow
            if schema.names != ["text"] or not pa.types.is_string(schema.field("text").type):
                raise ValueError(f"Unexpected Parquet schema: {path}")
            rows, groups = parquet.metadata.num_rows, parquet.num_row_groups
            if rows <= 0 or groups <= 0:
                raise ValueError(f"Empty Parquet shard: {path}")
        finally:
            parquet.close()
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"Shard changed during scan: {path}")
        files.append({
            "file": name, "split": "validation" if index == train_shards else "train",
            "bytes": before.st_size, "mtime_ns": before.st_mtime_ns,
            "rows": rows, "row_groups": groups,
        })
    return files


def build(source=SOURCE, output=OUTPUT, train_shards=TRAIN_SHARDS):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    first = scan(source, train_shards)
    second = scan(source, train_shards)
    if first != second:
        raise ValueError("Shard metadata changed during verification")
    totals = {
        split: {
            "shards": sum(item["split"] == split for item in first),
            "rows": sum(item["rows"] for item in first if item["split"] == split),
            "bytes": sum(item["bytes"] for item in first if item["split"] == split),
        }
        for split in ("train", "validation")
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as temp:
        stage = Path(temp)
        references = stage / "shards.jsonl"
        with references.open("x", encoding="utf-8", newline="\n") as stream:
            for item in first:
                stream.write(json.dumps(item) + "\n")
        manifest = {
            "status": "testing-only-shard-references",
            "training_ready": False,
            "testing_use_only": True,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_directory": str(source),
            "source_identity": "Local filenames match the nanochat ClimbMix shuffle; origin has not been verified.",
            "upstream_nvidia": "https://huggingface.co/datasets/nvidia/Nemotron-ClimbMix",
            "upstream_terms": "NVIDIA dataset card states CC BY-NC 4.0 and research and development only.",
            "reshuffled_mirror": "https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle",
            "mirror_terms": "The mirror README contains an MIT license marker; relationship to upstream terms needs review.",
            "citation": "Diao et al., CLIMB: CLustering-based Iterative Data Mixture Bootstrapping for Language Model Pre-training, https://arxiv.org/abs/2504.13161",
            "split_method": "Nanochat convention: indices 00000 through 06541 train; index 06542 validation.",
            "counts": totals,
            "references": {"file": references.name, "sha256": sha256_file(references)},
            "limitations": [
                "References only: no data was copied, content reviewed, or training run.",
                "Only Parquet footer schema, row counts, row-group counts, file sizes and modification times were checked twice.",
                "Shard contents, remote provenance, source-file cryptographic hashes and completeness of underlying content were not verified.",
                "Validation is a nanochat shard convention, not a confirmed official NVIDIA held-out split.",
                "Privacy, rights for underlying works, duplicates and cross-source/evaluation leakage remain unresolved.",
            ],
        }
        write_json(stage / "manifest.json", manifest)
        validation = {
            "status": "verified-shard-metadata-only", "training_ready": False,
            "manifest_sha256": sha256_file(stage / "manifest.json"),
            "references_sha256": sha256_file(references),
            "checks": "Repeated full filename and Parquet footer metadata scan; did not hash or read all content.",
            "counts": totals,
        }
        write_json(stage / "validation.json", validation)
        stage.rename(output)
    return manifest


if __name__ == "__main__":
    print(json.dumps(build()["counts"]), flush=True)
