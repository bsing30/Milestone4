#!/usr/bin/env python3
"""
Synthetic data generator for Milestone 4.

Creates a large tabular dataset (10M+ rows) with mixed numerical/categorical
features and a deterministic label. Output is written as Parquet (default)
or CSV in an output directory.

Reproducibility:
- Use --seed to generate identical outputs across runs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetSpec:
    rows: int
    seed: int
    chunksize: int
    fmt: str
    output_dir: str


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def make_chunk(rng: np.random.Generator, n: int, offset: int) -> pd.DataFrame:
    # Stable row id for join/debug.
    row_id = np.arange(offset, offset + n, dtype=np.int64)

    # Numerical features (some correlated).
    x1 = rng.normal(0, 1, size=n)
    x2 = 0.5 * x1 + rng.normal(0, 1, size=n)
    x3 = rng.uniform(-2, 2, size=n)
    x4 = rng.normal(2, 3, size=n)
    x5 = rng.exponential(1.0, size=n)

    # Categorical features.
    cat1 = rng.choice(["A", "B", "C", "D"], size=n, p=[0.25, 0.25, 0.25, 0.25])
    cat2 = rng.choice(["X", "Y", "Z"], size=n, p=[0.6, 0.3, 0.1])
    cat3 = rng.integers(0, 50, size=n).astype(str)  # higher cardinality

    # Deterministic label (probabilistic threshold but deterministic given seed).
    linear = (
        1.2 * x1
        - 0.7 * x2
        + 0.4 * x3
        + 0.1 * x4
        - 0.2 * np.log1p(x5)
        + (cat1 == "A") * 0.3
        + (cat2 == "Z") * 0.8
        + (cat3.astype(int) % 10 == 0) * 0.2
    )
    p = _sigmoid(linear)
    # Use a second RNG draw for labels (still deterministic because rng is seeded).
    label = (rng.random(size=n) < p).astype(np.int8)

    # Deterministic timestamp (required for seeded reproducibility checks).
    # Use a fixed epoch and offset by row_id so values are stable across runs.
    base_ts = pd.Timestamp("2026-01-01T00:00:00Z")
    ts = base_ts + pd.to_timedelta(row_id % 86_400, unit="s")
    df = pd.DataFrame(
        {
            "row_id": row_id,
            "ts": ts,
            "x1": x1.astype(np.float32),
            "x2": x2.astype(np.float32),
            "x3": x3.astype(np.float32),
            "x4": x4.astype(np.float32),
            "x5": x5.astype(np.float32),
            # Use plain Python strings / object dtype for broad compatibility across pandas versions.
            "cat1": cat1.astype(str),
            "cat2": cat2.astype(str),
            "cat3": cat3.astype(str),
            "label": label,
        }
    )
    return df


def write_dataset(spec: DatasetSpec) -> Path:
    out_dir = Path(spec.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(spec.seed)

    n_chunks = math.ceil(spec.rows / spec.chunksize)
    offset = 0

    for i in range(n_chunks):
        n = min(spec.chunksize, spec.rows - offset)
        df = make_chunk(rng, n=n, offset=offset)
        offset += n

        if spec.fmt == "parquet":
            fp = data_dir / f"part-{i:05d}.parquet"
            df.to_parquet(fp, index=False)
        elif spec.fmt == "csv":
            fp = data_dir / f"part-{i:05d}.csv"
            df.to_csv(fp, index=False)
        else:
            raise ValueError(f"Unsupported format: {spec.fmt}")

    # Keep metadata deterministic for reproducibility checks.
    # Use relative paths / placeholders so `diff -r run1 run2` succeeds.
    meta_spec = asdict(spec)
    meta_spec["output_dir"] = "<OUTPUT_DIR>"
    meta = {
        "created_utc": "2026-01-01T00:00:00+00:00",
        "spec": meta_spec,
        "schema": {c: str(t) for c, t in zip(df.columns, df.dtypes)},  # last chunk
        "files": n_chunks,
        "data_path": "data",
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir


def parse_args() -> DatasetSpec:
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=1_000, help="Number of rows to generate.")
    p.add_argument("--seed", type=int, default=42, help="Seed for reproducibility.")
    p.add_argument(
        "--chunksize",
        type=int,
        default=250_000,
        help="Rows per output file (keeps memory bounded).",
    )
    p.add_argument("--format", choices=["parquet", "csv"], default="parquet")
    p.add_argument("--output", default="data_out", help="Output directory.")
    args = p.parse_args()
    return DatasetSpec(
        rows=args.rows,
        seed=args.seed,
        chunksize=args.chunksize,
        fmt=args.format,
        output_dir=args.output,
    )


def main() -> None:
    spec = parse_args()
    out_dir = write_dataset(spec)
    print(f"Wrote dataset to: {out_dir.resolve()}")
    print(f"- Format: {spec.fmt}")
    print(f"- Rows: {spec.rows:,}")
    print(f"- Seed: {spec.seed}")
    print(f"- Files: {len(list((out_dir / 'data').glob('*')))}")


if __name__ == "__main__":
    main()

