#!/usr/bin/env python3
"""
Milestone 4 - Distributed feature engineering pipeline.

Implements:
- Local baseline using pandas (single-machine)
- Distributed pipeline using Spark (local[*] by default, but works on a cluster)

Outputs:
- Engineered features written to output directory
- metrics.json with runtime + configuration for reporting

The goal is deterministic feature engineering with quantitative performance comparison.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml


@dataclass(frozen=True)
class RunConfig:
    input_dir: str
    output_dir: str
    fmt: str
    seed: int
    spark_master: str
    shuffle_partitions: int
    repartition_n: int
    numeric_cols: List[str]
    categorical_cols: List[str]
    label_col: str
    local_rows_cap: int


def _load_yaml(path: str) -> Dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _discover_input_data(input_dir: str) -> Tuple[str, str]:
    base = Path(input_dir)
    if (base / "data").exists():
        base = base / "data"
    if not base.exists():
        raise FileNotFoundError(f"Input directory not found: {base}")

    # Prefer Parquet if any exists.
    parquet = sorted(base.glob("*.parquet"))
    if parquet:
        return str(base), "parquet"
    csv = sorted(base.glob("*.csv"))
    if csv:
        return str(base), "csv"
    raise FileNotFoundError(f"No .parquet or .csv files found in {base}")


def run_local_pandas(cfg: RunConfig) -> Dict[str, Any]:
    import numpy as np
    import pandas as pd

    in_path, detected_fmt = _discover_input_data(cfg.input_dir)
    fmt = cfg.fmt or detected_fmt

    t0 = time.perf_counter()
    if fmt == "parquet":
        files = sorted(Path(in_path).glob("*.parquet"))
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    else:
        files = sorted(Path(in_path).glob("*.csv"))
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    if cfg.local_rows_cap and len(df) > cfg.local_rows_cap:
        df = df.iloc[: cfg.local_rows_cap].copy()

    # Deterministic transformations
    # - numeric scaling (z-score)
    for c in cfg.numeric_cols:
        mu = df[c].mean()
        sig = df[c].std(ddof=0) or 1.0
        df[f"{c}_z"] = (df[c] - mu) / sig

    # - simple interactions
    df["x1_x2"] = df["x1"] * df["x2"]
    df["log_x5"] = np.log1p(df["x5"])

    # - categorical: frequency encoding
    for c in cfg.categorical_cols:
        freq = df[c].value_counts(dropna=False)
        df[f"{c}_freq"] = df[c].map(freq).astype("int64")

    # - groupby aggregations (per cat1)
    g = df.groupby("cat1", dropna=False, sort=True).agg(
        cat1_mean_x1=("x1", "mean"),
        cat1_mean_x3=("x3", "mean"),
        cat1_cnt=("row_id", "count"),
    )
    df = df.merge(g, on="cat1", how="left", validate="many_to_one")

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "local_features.parquet"
    df.to_parquet(out_path, index=False)
    t1 = time.perf_counter()

    return {
        "engine": "pandas",
        "input_format": fmt,
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "runtime_s": t1 - t0,
        "output": str(out_path),
        "notes": "Local baseline uses in-memory concat; cap via --local-rows-cap for speed.",
    }


def run_distributed_spark(cfg: RunConfig) -> Dict[str, Any]:
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
    from pyspark.sql import SparkSession, functions as F

    in_path, detected_fmt = _discover_input_data(cfg.input_dir)
    fmt = cfg.fmt or detected_fmt

    t0 = time.perf_counter()
    spark = (
        SparkSession.builder.appName("milestone4-feature-engineering")
        .master(cfg.spark_master)
        .config("spark.sql.shuffle.partitions", str(cfg.shuffle_partitions))
        .getOrCreate()
    )

    # Read
    if fmt == "parquet":
        df = spark.read.parquet(in_path)
    else:
        df = spark.read.option("header", True).csv(in_path, inferSchema=True)

    # Deterministic repartitioning for stable-ish performance experiments
    if cfg.repartition_n:
        df = df.repartition(cfg.repartition_n)

    # Numeric: assemble -> scale -> explode scaled vector into columns
    num_vec = VectorAssembler(inputCols=cfg.numeric_cols, outputCol="num_vec")
    scaler = StandardScaler(inputCol="num_vec", outputCol="num_scaled", withMean=True, withStd=True)

    # Categoricals: index + onehot
    indexers = [
        StringIndexer(
            inputCol=c,
            outputCol=f"{c}_idx",
            handleInvalid="keep",
            stringOrderType="alphabetAsc",  # deterministic ordering
        )
        for c in cfg.categorical_cols
    ]
    encoder = OneHotEncoder(
        inputCols=[f"{c}_idx" for c in cfg.categorical_cols],
        outputCols=[f"{c}_oh" for c in cfg.categorical_cols],
        handleInvalid="keep",
    )

    pipe = Pipeline(stages=[num_vec, scaler, *indexers, encoder])
    model = pipe.fit(df)
    out = model.transform(df)

    # Derived features
    out = out.withColumn("x1_x2", F.col("x1") * F.col("x2")).withColumn("log_x5", F.log1p(F.col("x5")))

    # Frequency encoding (deterministic)
    for c in cfg.categorical_cols:
        freq = out.groupBy(F.col(c)).agg(F.count(F.lit(1)).alias(f"{c}_freq"))
        out = out.join(freq, on=c, how="left")

    # Groupby agg per cat1
    g = (
        out.groupBy("cat1")
        .agg(
            F.avg("x1").alias("cat1_mean_x1"),
            F.avg("x3").alias("cat1_mean_x3"),
            F.count(F.lit(1)).alias("cat1_cnt"),
        )
        .cache()
    )
    out = out.join(g, on="cat1", how="left")

    # Materialize to measure runtime fairly
    rows = out.count()

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = str((out_dir / "spark_features").resolve())
    out.write.mode("overwrite").parquet(out_path)

    t1 = time.perf_counter()
    spark.stop()

    return {
        "engine": "spark",
        "input_format": fmt,
        "rows": int(rows),
        "shuffle_partitions": cfg.shuffle_partitions,
        "repartition_n": cfg.repartition_n,
        "runtime_s": t1 - t0,
        "output": out_path,
        "notes": "Spark pipeline: StandardScaler + OneHotEncoder + deterministic StringIndexer ordering.",
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--input", default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--format", choices=["parquet", "csv"], default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--mode",
        choices=["local", "spark", "both"],
        default="both",
        help="Which pipelines to run. Use 'local' if Spark/Java is unavailable.",
    )
    p.add_argument("--spark-master", default=None)
    p.add_argument("--shuffle-partitions", type=int, default=None)
    p.add_argument("--partitions", type=int, default=None)
    p.add_argument(
        "--local-rows-cap",
        type=int,
        default=1_000_000,
        help="Cap local baseline rows to avoid OOM on big runs (set 0 to disable).",
    )
    return p.parse_args()


def build_run_config(args: argparse.Namespace) -> RunConfig:
    cfg = _load_yaml(args.config)
    pipe = cfg.get("pipeline", {})
    spark = (pipe.get("spark") or {})
    feats = (pipe.get("features") or {})
    data = cfg.get("data", {})

    input_dir = args.input or pipe.get("input_dir") or data.get("output_dir") or "data_out"
    output_dir = args.output or pipe.get("output_dir") or "features_out"
    fmt = args.format or data.get("format") or "parquet"
    seed = int(args.seed if args.seed is not None else data.get("seed", 42))

    return RunConfig(
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        fmt=str(fmt) if fmt else "",
        seed=seed,
        spark_master=str(args.spark_master or spark.get("master", "local[*]")),
        shuffle_partitions=int(args.shuffle_partitions or spark.get("shuffle_partitions", 200)),
        repartition_n=int(args.partitions or spark.get("partitions", 200)),
        numeric_cols=list(feats.get("numeric_cols", ["x1", "x2", "x3", "x4", "x5"])),
        categorical_cols=list(feats.get("categorical_cols", ["cat1", "cat2", "cat3"])),
        label_col=str(feats.get("label_col", "label")),
        local_rows_cap=int(args.local_rows_cap),
    )


def main() -> None:
    args = parse_args()
    cfg = build_run_config(args)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics: Dict[str, Any] = {
        "config": {
            "input_dir": cfg.input_dir,
            "output_dir": cfg.output_dir,
            "format": cfg.fmt,
            "seed": cfg.seed,
            "spark_master": cfg.spark_master,
            "shuffle_partitions": cfg.shuffle_partitions,
            "repartition_n": cfg.repartition_n,
            "numeric_cols": cfg.numeric_cols,
            "categorical_cols": cfg.categorical_cols,
            "local_rows_cap": cfg.local_rows_cap,
        }
    }

    exit_code = 0

    if args.mode in ("local", "both"):
        metrics["local"] = run_local_pandas(cfg)

    if args.mode in ("spark", "both"):
        try:
            metrics["distributed"] = run_distributed_spark(cfg)
        except Exception as e:
            metrics["distributed_error"] = {
                "type": type(e).__name__,
                "message": str(e),
                "hint": (
                    "Spark requires a Java runtime. Install Java (Temurin 17+) and set JAVA_HOME, "
                    "then re-run with --mode spark or --mode both."
                ),
            }
            # Non-zero so failures are obvious during sanity checks.
            exit_code = 2

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"\nWrote metrics to: {(out_dir / 'metrics.json').resolve()}")
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()

