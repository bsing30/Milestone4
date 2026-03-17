## Milestone 4 — Distributed Feature Engineering (Module 5)

This repository contains a **reproducible synthetic data generator** and a **feature engineering pipeline** with:

- **Local baseline** (pandas)
- **Distributed pipeline** (Spark / PySpark)

All deliverables are at the **repo root**, as required.

### Files

- `generate_data.py`: creates synthetic tabular data (10M+ rows supported) with **seeded randomness**
- `pipeline.py`: runs **local vs distributed** feature engineering and writes outputs + metrics
- `REPORT.md`: performance + architecture analysis template (fill in numbers from your runs)
- `requirements.txt`: Python dependencies
- `config.yaml`: default configuration

### Setup

Create a virtualenv (recommended) and install deps.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org --trusted-host pypi.python.org -r requirements.txt
```

### Java requirement (for Spark)

The distributed pipeline uses **Spark**, which requires **Java**.

- Install **Temurin JDK 17** (or newer)
- Ensure `java -version` works
- Set `JAVA_HOME` if needed:

```bash
export JAVA_HOME=$(/usr/libexec/java_home)
```

### Generate data

Small sanity run:

```bash
python3 generate_data.py --rows 1000 --seed 42 --output data_out --format parquet
```

Benchmark run (10M rows):

```bash
python3 generate_data.py --rows 10000000 --seed 42 --output data_out --format parquet
```

Reproducibility check:

```bash
python3 generate_data.py --rows 100 --seed 42 --output run1
python3 generate_data.py --rows 100 --seed 42 --output run2
diff -r run1 run2
```

### Run the pipeline (local + distributed)

Small sanity run:

```bash
python3 pipeline.py --mode both --input data_out --output features_out --format parquet --local-rows-cap 10000
```

If Spark/Java is not installed yet, you can still run the local baseline:

```bash
python3 pipeline.py --mode local --input data_out --output features_out --format parquet --local-rows-cap 10000
```

Benchmark run:

```bash
python3 pipeline.py --mode both --input data_out --output features_out --format parquet --local-rows-cap 1000000
```

Outputs:

- `features_out/local_features.parquet`
- `features_out/spark_features/` (Parquet directory)
- `features_out/metrics.json` (runtime + config)

### Notes for REPORT.md

Use `features_out/metrics.json` to fill in runtime numbers. For Spark-specific metrics (shuffle, memory, utilization), use the **Spark UI** while the job runs and include screenshots in `REPORT.md` if required.

