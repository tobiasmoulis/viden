# Operations Runbook

Verified operational procedures for setting up, downloading data, executing daily incremental runs and historical backfills, verifying idempotency, handling the 70-day holdout, and troubleshooting the CorpTech Enterprise Spark Lakehouse.

---

## 1. Prerequisites & Environment Setup

- **Required:** Docker Desktop (with Docker Compose v2)
- **Optional (local linting / IDE support):** [`uv`](https://docs.astral.sh/uv/) (Python 3.11–3.12)

1. Create your local environment file from the template and populate your Cloudflare R2 credentials:
   ```bash
   cp .env.example .env
   ```
   Ensure `.env` sets `R2_PREFIX=course-2026/archives` (or the prefix provided by your instructor). On Linux/macOS, set `AIRFLOW_UID` to `id -u`.

2. Build and start the local stack:
   ```bash
   docker compose up -d --build
   ```
   To include the optional local **MinIO** S3-compatible object store:
   ```bash
   docker compose --profile minio up -d --build
   ```

3. Verify all services are healthy:
   ```bash
   docker compose ps
   ```

---

## 2. Downloading & Verifying the Landing Dataset

The downloader reads `MANIFEST.sha256` under `R2_PREFIX`, downloads and SHA-256-verifies the ZIP archive, extracts the full 200-day development dataset (`2026-01-01` – `2026-07-19`) into `./data/landing`, and validates all 10 required dataset directories.

### macOS / Linux / Git Bash
```bash
# Download & verify using MANIFEST.sha256 from Cloudflare R2 (.env)
./scripts/download_data.sh

# Force re-download if ./data/landing already exists
./scripts/download_data.sh --force

# Verify existing ./data/landing without re-downloading
./scripts/download_data.sh --verify-only
```

### Windows (PowerShell)
```powershell
.\scripts\download_data.ps1
.\scripts\download_data.ps1 -Force
.\scripts\download_data.ps1 -VerifyOnly
```

### Inside the Spark Container (no local Python/uv required)
```bash
docker compose run --rm spark-master python3 /opt/workspace/scripts/download_data.py
```

---

## 3. Running Individual PySpark Jobs & Unit Tests

Execute any Medallion job or DQ gate directly inside `spark-master`:

```bash
# Example single-day Bronze -> Silver -> Gold -> Gate execution
docker compose exec spark-master spark-submit --master spark://spark-master:7077 \
  /opt/workspace/spark_jobs/bronze/ingest_hr.py --batch-date 2026-01-14

docker compose exec spark-master spark-submit --master spark://spark-master:7077 \
  /opt/workspace/spark_jobs/silver/transform_employees_scd2.py --batch-date 2026-01-14

docker compose exec spark-master spark-submit --master spark://spark-master:7077 \
  /opt/workspace/spark_jobs/gold/build_project_profitability.py --batch-date 2026-01-14

docker compose exec spark-master spark-submit --master spark://spark-master:7077 \
  /opt/workspace/dq/run_gate.py --layer gold --batch-date 2026-01-14 --strict

# Bonus Phase 8: Train Spark MLlib churn model on 200-day leak-free Gold features
docker compose exec spark-master sh -c \
  'umask 000 && spark-submit --master spark://spark-master:7077 --driver-memory 2g \
   /opt/workspace/spark_jobs/gold/train_churn_model.py --batch-date 2026-07-19'
```

### Running Tests & Linters
```bash
# Full PySpark & DQ unit test suite inside Docker
docker compose run --rm spark-master pytest -v

# Local formatting, lint, shell syntax, and Compose checks (matching GitHub CI)
ruff check .
ruff format --check .
bash -n scripts/download_data.sh
docker compose config --quiet
```

---

## 4. Daily Runs, Historical Backfills & 70-Day Holdout Readiness

### A. Single-Day & Multi-Day Runs via Apache Airflow
1. Open Airflow at `http://localhost:8080` (`admin` / `admin`) and unpause `medallion_daily_pipeline`.
2. Trigger a single logical date or incremental backfill via CLI:
   ```bash
   # Trigger a single daily run
   docker compose exec airflow-scheduler \
     airflow dags trigger medallion_daily_pipeline --logical-date 2026-07-19

   # Incremental Airflow backfill (e.g., 14-day slice or 70-day holdout window)
   docker compose exec airflow-scheduler \
     airflow dags backfill medallion_daily_pipeline \
       --start-date 2026-07-20 --end-date 2026-09-27
   ```
   The DAG enforces `max_active_runs=1`, `retries=2` (`retry_delay=2m`), `execution_timeout=30m`, `umask 000`, and structured `_on_task_failure` logging.

### B. Fast Single-JVM Historical Backfill (`scripts/run_backfill.py`)
Running 200 days through individual Airflow `spark-submit` tasks launches 4,600 separate JVMs. For rapid historical backfills on local Docker hardware, use `scripts/run_backfill.py`, which reuses the exact production Bronze/Silver/Gold schemas, transformation code, and strict DQ gates inside a single Spark cluster application:

```bash
# 14-day development slice (bulk mode)
docker compose exec spark-master sh -c \
  'umask 000 && spark-submit --master spark://spark-master:7077 --driver-memory 2g \
   /opt/workspace/scripts/run_backfill.py \
   --start-date 2026-01-01 --end-date 2026-01-14 --mode bulk'

# Full 200-day backfill + double-pass idempotency check on 2026-07-19
docker compose exec spark-master sh -c \
  'umask 000 && spark-submit --master spark://spark-master:7077 --driver-memory 2g \
   /opt/workspace/scripts/run_backfill.py \
   --start-date 2026-01-01 --end-date 2026-07-19 --mode bulk \
   --verify-idempotency-date 2026-07-19'

# Incremental day-by-day execution (e.g., 70-day evaluation holdout 2026-07-20..2026-09-27)
docker compose exec spark-master sh -c \
  'umask 000 && spark-submit --master spark://spark-master:7077 --driver-memory 2g \
   /opt/workspace/scripts/run_backfill.py \
   --start-date 2026-07-20 --end-date 2026-09-27 --mode daily'
```

### Verified 200-Day Backfill Benchmarks (`2026-01-01` – `2026-07-19`, Docker Spark 2 cores)

| Stage | Observed Duration | Verified Output |
| :--- | ---: | :--- |
| Bronze bulk ingestion (10 tables, 200 days) | **~25 s** | `240,000` employee snapshots, `507,382` timesheets, `601,497` CRM events, `852` weekday FX rows |
| Silver dimensions & FX (`clients`, `projects`, `employees_scd2`, `fx_rates`, `survey_questions`) | **28.96 s** | `1,399` SCD2 versions (`0` overlaps), `1,200` daily FX rows (`0` NULL) |
| Silver daily facts (`timesheets`, `invoices`, `expenses`, `crm_events`) + 800 daily audit rows | **122.40 s** | `370,596` valid / `90,710` quarantined timesheets (`4,035` zombies), `61,832` valid / `648` orphan invoices, `92,264` expenses, `601,497` CRM events (`VIP_CORP_001` = `45.03%`) |
| Silver pulse surveys (16 active Wave 1 & Wave 2 dates) | **330.27 s** | `1,943` valid / `11` quarantined responses, `19,431` valid / `109` quarantined answers |
| Gold layer (5 marts + anonymized comments) + strict Gold DQ gate | **124.99 s** | `5,600` project-months (`€354.42M` net rev), `294` dept-cat-months, `188,326` CRM rows, `173` HR eNPS cohorts, `1,200` churn rows (`40` quarterly churners), `19,156` curated comments |
| **Total 200-day backfill (`app-20261203134334-0002`)** | **711.19 s (11.9 min)** | `1,681` DQ audit rows (`1,477 PASS`, `204 WARN`, **`0 FAIL`**) |

### Holdout Readiness (`2026-07-20` – `2026-09-27`)
- Daily Bronze and Silver fact tables use atomic partition replacement (`replaceWhere _batch_date = DATE '<ds>'`), so dropping unseen holdout partitions (`date=2026-07-20`+) appends only the new day without rewriting prior partitions.
- `silver_employees_scd2` and `silver_fx_rates_daily` compute `effective_end_date = max(batch_date, max_bronze_date)` so historical re-runs never truncate newer versions or rates.
- `gold_employee_churn_features` freezes feature extraction at `--cutoff-date 2026-01-17` (configurable for out-of-time holdout scoring) with zero feature leakage.

---

## 5. Idempotency Verification Procedure

To prove zero duplicate rows or drift on re-runs, execute the full single-day incremental pipeline twice on the same `batch_date` via `--verify-idempotency-date`:

```bash
docker compose exec spark-master sh -c \
  'umask 000 && spark-submit --master spark://spark-master:7077 --driver-memory 2g \
   /opt/workspace/scripts/run_backfill.py \
   --start-date 2026-07-19 --end-date 2026-07-19 --mode daily \
   --verify-idempotency-date 2026-07-19'
```

**Verified result on `2026-07-19` (post 200-day backfill):**
- `[IDEMPOTENCY] PASSED — exact count match across all 38 Delta tables!`
  - Bronze (10/10), Silver (11/11), Silver Quarantine (10/10), Gold (6/6), and `dq/dq_audit_results` (`1,681` rows, atomic Delta `MERGE` keyed on `(batch_date, layer, table_name, check_name)`) matched identically between Pass 1 and Pass 2.

---

## 6. Service Web UIs

| Service | URL | Notes |
| :--- | :--- | :--- |
| **Apache Airflow** | `http://localhost:8080` | Default login: `admin` / `admin` |
| **Spark Master UI** | `http://localhost:8081` | Cluster workers & active applications |
| **Spark Worker UI** | `http://localhost:8082` | Worker executors & logs |
| **Spark History Server** | `http://localhost:18080` | Completed job stages & skew inspection |
| **Streamlit Reporting App** | `http://localhost:8501` | 4 business/DQ tabs reading Gold & DQ via DuckDB |
| **MinIO Console** *(optional profile)* | `http://localhost:9001` | Default login: `minioadmin` / `minioadmin` |

---

## 7. Troubleshooting & Resetting State

- **Cross-container file permission errors (`AccessDeniedException` on `_delta_log`):**
  All Spark services (`spark-master`, `spark-worker`, `spark-history`) and Airflow `_spark_submit_cmd` invocations run with `umask 000` so Delta files written by one container remain writable by others. If files were created manually outside `umask 000`, run `chmod -R a+rwX ./lakehouse`.
- **Airflow `spark-submit` driver callback timeouts:**
  `docker/airflow/Dockerfile` sets `spark.driver.bindAddress 0.0.0.0` so executors on `spark-worker` can reach the client-mode driver running inside `airflow-scheduler`. Rebuild images with `docker compose up -d --build` after Dockerfile updates.
- **Weekend `fx_rates` sensor behavior:**
  No `fx_rates` landing files exist on Saturdays/Sundays (`isoweekday > 5`). Both `sense_landing_files` in Airflow and `ingest_fx_rates.py` / `dq_bronze_gate` explicitly allow missing weekend `fx_rates` while enforcing weekdays strictly; `transform_fx_rates.py` forward-fills weekend rates via LOCF.
- **Delta metadata slowness on local Docker (2 cores):**
  `spark_jobs/common/spark_session.py` sets `spark.databricks.delta.snapshotPartitions` equal to `spark.sql.shuffle.partitions` (`8`, and `2` in `tests/conftest.py`) instead of Delta's default `50`. Avoid running two Spark containers concurrently on low-core laptops to prevent CPU contention.
- **Streamlit showing stale counts after a new Spark run:**
  Click **Refresh Data Cache** in the Streamlit sidebar (`st.cache_data.clear()`), or wait up to 60 seconds for the `@st.cache_data(ttl=60)` TTL to expire.
- **Clean Lakehouse outputs (keep downloaded `./data/landing`):**
  ```bash
  rm -rf ./lakehouse/*
  ```
- **Stop Docker stack & free RAM (preserves Postgres volume & `./lakehouse`):**
  ```bash
  docker compose down
  ```
- **Full Stack Reset (wipes Airflow Postgres metadata database):**
  ```bash
  docker compose down -v && docker compose up -d --build
  ```
