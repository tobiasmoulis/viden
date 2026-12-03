# CorpTech Enterprise Spark Lakehouse & Medallion Pipeline

End-to-end **Apache Spark + Delta Lake + Apache Airflow + DuckDB/Streamlit** Medallion Lakehouse (`Bronze → Silver → Gold`) for **CorpTech Consulting**, covering HR, Finance, CRM, and Employee eNPS domains across 200 development days (`2026-01-01` – `2026-07-19`) and ready for incremental 70-day holdout evaluation (`2026-07-20` – `2026-09-27`).

- **Architecture, Data Contracts & Spark UI Skew Analysis:** [`docs/architecture.md`](./docs/architecture.md)
- **Operations, Backfill & Idempotency Runbook:** [`docs/runbook.md`](./docs/runbook.md)
- **14-Day Data Sanity Checks & KPI Glossary:** [`docs/SANITY_CHECKS.md`](./docs/SANITY_CHECKS.md)
- **Assignment Specification:** [`docs/STUDENT_ASSIGNMENT.md`](./docs/STUDENT_ASSIGNMENT.md)
- **Release & Hardening History:** [`CHANGELOG.md`](./CHANGELOG.md)

---

## Repository Layout

```text
.
├── .github/workflows/ci.yml        # CI & Security (uv, ruff, pytest, Gitleaks, Semgrep, Trivy)
├── docker/
│   ├── airflow/Dockerfile          # Airflow 2.10.5 (LocalExecutor) + PySpark 3.5.5 + Delta JARs
│   ├── reporting/Dockerfile        # Streamlit + DuckDB (pre-installed delta extension) + Plotly
│   └── spark/Dockerfile            # Spark 3.5.5 + Delta Lake 3.3.0 + Hadoop-AWS 3.3.4 JARs
├── docker-compose.yml              # Full local stack (+ optional --profile minio)
├── scripts/
│   ├── download_data.{py,sh,ps1}   # Manifest-driven Cloudflare R2 downloader & SHA-256 verifier
│   └── run_backfill.py             # Bulk & incremental daily backfill + idempotency verifier
├── dags/
│   └── medallion_daily_dag.py      # Fully wired 23-task Airflow DAG with strict DQ gates
├── spark_jobs/
│   ├── common/                     # Shared SparkSession factory & idempotent Delta I/O helpers
│   ├── bronze/                     # All 10 raw Bronze ingestion jobs (zero lossy transforms)
│   ├── silver/                     # All 11 Silver tables + Quarantine (SCD2, LOCF FX, skew join)
│   └── gold/                       # All 5 Gold data marts + anonymized Gold survey comments
├── dq/
│   ├── framework.py                # Concurrency-safe Delta MERGE audit logger & gate enforcer
│   ├── checks.py                   # Reusable Hard/Soft DQ rules (PK, SCD2, EUR, quarantine ratio)
│   └── run_gate.py                 # Centralized Bronze / Silver / Gold strict DQ gate CLI
├── reporting/
│   ├── db.py                       # DuckDB `delta_scan` & quarantine `UNNEST(dq_reasons)` helpers
│   ├── views.py                    # 4 interactive Plotly business & DQ views
│   └── app.py                      # Streamlit multi-tab app reading strictly Gold / DQ / Quarantine
├── tests/                          # PySpark, DQ gate, regression, downloader & reporting tests
└── docs/
    ├── architecture.md             # Diagram, contracts, SCD2, Spark UI skew screenshots
    ├── runbook.md                  # Setup, 200-day backfill benchmarks, idempotency & troubleshooting
    └── images/                     # Spark History Server skew baseline vs. optimized screenshots
```

---

## Quickstart

### 1. Start the Docker Stack
```bash
cp .env.example .env
# Fill in R2_* credentials in .env (R2_PREFIX=course-2026/archives)
docker compose up -d --build
```

### 2. Download & Verify the 200-Day Landing Dataset
```bash
# macOS / Linux / Git Bash
./scripts/download_data.sh

# Windows (PowerShell)
.\scripts\download_data.ps1
```

### 3. Run the Full 200-Day Backfill & Idempotency Check
```bash
docker compose exec spark-master sh -c \
  'umask 000 && spark-submit --master spark://spark-master:7077 --driver-memory 2g \
   /opt/workspace/scripts/run_backfill.py \
   --start-date 2026-01-01 --end-date 2026-07-19 --mode bulk \
   --verify-idempotency-date 2026-07-19'
```
*(Or trigger incremental daily runs via Apache Airflow at `http://localhost:8080` — see [`docs/runbook.md`](./docs/runbook.md) for Airflow CLI and 70-day holdout commands.)*

### 4. Run Unit & Regression Tests
```bash
docker compose run --rm spark-master pytest -v
```

---

## Local Service URLs

| Service | URL | Credentials |
| :--- | :--- | :--- |
| **Streamlit Reporting UI** | http://localhost:8501 | — |
| **Apache Airflow** | http://localhost:8080 | `admin` / `admin` |
| **Spark Master UI** | http://localhost:8081 | — |
| **Spark Worker UI** | http://localhost:8082 | — |
| **Spark History Server** | http://localhost:18080 | — |
| **MinIO Console** *(optional)* | http://localhost:9001 | `minioadmin` / `minioadmin` |

---

## Implemented Medallion Highlights

- **Bronze (10/10 tables):** Explicit raw schemas, technical lineage metadata (`_batch_date`, `_ingested_at`, `_source_file`), graceful weekend `fx_rates` & pulse `employee_surveys` handling, atomic `replaceWhere` idempotency.
- **Silver (11/11 tables + Quarantine):** True half-open `[valid_from, valid_to)` SCD Type 2 (`silver_employees_scd2`), calendar-spine LOCF `silver_fx_rates_daily`, dual ISO/`DD.MM.YYYY` invoice dates with negative credit notes & orphan quarantine, zombie timesheet detection, Broadcast + AQE skew mitigation for `VIP_CORP_001` (`45.03%`, Spark UI proof in [`docs/architecture.md`](./docs/architecture.md)), and exploded eNPS/Likert survey answers.
- **Gold (5 Marts + Anonymized Comments):** `gold_project_profitability` (point-in-time SCD2 labor cost, zero fan-out), `gold_department_finance`, `gold_client_engagement`, `gold_hr_enps_analytics`, leak-free Day 17 `gold_employee_churn_features` (`compa_ratio` + 90-day target), and PII-free `gold_hr_survey_comments`.
- **DQ & Orchestration:** Concurrency-safe Delta `MERGE` audit logging (`dq_audit_results`), strict Bronze/Silver/Gold gates (`dq/run_gate.py`), and fully wired 23-task `medallion_daily_pipeline` DAG.
- **Reporting Layer:** 4 interactive Streamlit + DuckDB (`delta_scan`) views (Finance, HR/eNPS + filterable comments, CRM Engagement, Pipeline & DQ Health) reading strictly from Gold, DQ Audit, and Quarantine tables.
- **Bonus — Predictive Churn ML (`spark_jobs/gold/train_churn_model.py`):** Spark MLlib pipeline comparing regularized `LogisticRegression`, `RandomForest`, and `GBTClassifier` on leak-free Day 17 `gold_employee_churn_features` (selected `LogisticRegression`, Validation **ROC-AUC = `0.7037`**, top drivers: *Wave 1 eNPS*, *Months Since Last Promotion*, *Career Growth*, *Compa-Ratio*, *Work-Life Balance*), surfaced directly in Streamlit Tab 2.
