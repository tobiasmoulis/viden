# Changelog

All notable changes to the CorpTech Enterprise Spark Lakehouse & Medallion Pipeline are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [Unreleased] — `feat/bonus-churn-ml` (2026-12-03)

Completed **Phase 8 — Bonus (+10 pts): Spark MLlib Predictive Employee Churn Pipeline & HR Dashboard Integration**.

### Added

- **`spark_jobs/gold/train_churn_model.py`**: Leak-free Spark MLlib binary classification pipeline over `gold/gold_employee_churn_features` comparing 3 regularized class-weighted classifiers (`LogisticRegression`, `RandomForestClassifier`, `GBTClassifier`) on a deterministic 80/20 stratified split (preprocessing `Imputer`, `StringIndexer`, `OneHotEncoder`, `StandardScaler` fit strictly on the training split), persisting 3 Gold Delta tables (`gold/gold_churn_model_metrics`, `gold/gold_churn_feature_importance`, `gold/gold_churn_predictions` with percentile-ranked `High`/`Medium`/`Low` risk tiers) and hard DQ audit checks.
- **`tests/test_churn_model.py`**: End-to-end PySpark MLlib unit test verifying median imputation on missing Wave 1 scores, ROC-AUC > `0.85` on synthetic signal, normalized feature importances, and valid probability/risk-tier outputs.

### Changed

- **`reporting/views.py` & `reporting/app.py`**: Surfaced the Bonus ML Churn section directly in Tab 2 (*HR, Attrition & eNPS*) — displaying winning model KPIs (`Validation ROC-AUC`, `PR-AUC`, High-Risk employee count), Top Churn Risk Drivers Plotly chart, Predicted Churn Risk Tiers by Department, and the full Train vs. Validation comparison table, reading strictly from Gold Delta tables via DuckDB.
- **`docker/spark/Dockerfile`**: Added `numpy>=1.26.0` so `pyspark.ml` runs natively inside Spark containers without modifying `pyproject.toml` or `uv.lock`.
- **`docs/runbook.md` & `README.md`**: Added Bonus MLlib churn model training command & results.

### Verified

- **200-day leak-free MLlib benchmark (`2026-07-19`, 1,200 employees / 40 quarterly churners):**
  - Selected model: **`LogisticRegression`** (ElasticNet `regParam=0.5`, `elasticNetParam=0.3`) — **Validation ROC-AUC = `0.7037`** (Train `0.8244`), outperforming `RandomForest` (`0.6444`) and `GBTClassifier` (`0.5555`).
  - Top 5 churn drivers: *Wave 1 eNPS Score (Q01)* (`53.2%`), *Months Since Last Promotion* (`21.7%`), *Q05 · Career Growth* (`12.7%`), *Compa-Ratio* (`10.2%`), *Q02 · Work-Life Balance* (`2.3%`).
- `tests/test_churn_model.py` PASS, Streamlit `AppTest` (`5` tabs, `28` metrics, `0` exceptions), live browser check on `http://localhost:8501`, and `ruff check` + `ruff format --check` clean.

---

## PR #10 — `feat/backfill-and-docs` (`62aa35f` / merge `fd21860`, 2026-12-03)

Completed **Phase 7 — Full 200-Day Backfill (`2026-01-01` – `2026-07-19`), Idempotency Verification, Holdout Readiness, and Final Documentation**.

### Added

- **`scripts/run_backfill.py`**: Reusable single-JVM Medallion backfill and idempotency verification runner supporting both vectorized `--mode bulk` (full historical ranges reusing exact Bronze/Silver/Gold schemas and transforms plus batched per-day `quarantine_ratio` audit logging) and `--mode daily` (incremental day-by-day execution for the 70-day holdout `2026-07-20` – `2026-09-27`), plus `--verify-idempotency-date` double-pass verification across all 38 Delta tables.
- **`write_delta_partition_range` & `write_quarantine_range` (`spark_jobs/common/io.py`)**: Contiguous `_batch_date` range replacement helpers with unit tests in `tests/test_common_io.py`, plus opt-in `start_batch_date` range support in `transform_timesheets.py`, `transform_invoices_expenses.py`, and `transform_crm_events.py` (100% backward-compatible with daily runs).

### Changed

- **`docs/runbook.md`**: Completed all sections with verified 14-day and 200-day backfill commands & timings (`711.19s` total), exact 38-table idempotency verification procedure & observed counts, 70-day holdout instructions, and project troubleshooting notes (`umask 000`, `spark.driver.bindAddress`, weekend `fx_rates`, `snapshotPartitions`, Streamlit cache refresh).
- **`docs/architecture.md` & `README.md`**: Updated status headers, atomic Delta `MERGE` audit logging description, `gold_hr_survey_comments` contract entry, valid-first `expenses` tie-breaker, and project quickstart instructions.

### Verified

- **Full 200-day backfill (`2026-01-01` – `2026-07-19`)** on Spark cluster (`app-20261203134334-0002`, `711.19s`): populated all 38 Delta tables (`240,000` employee snapshots → `1,399` SCD2 versions; `1,200` daily FX rows; `370,596` valid / `90,710` quarantined timesheets incl. `4,035` zombies; `61,832` valid / `648` orphan invoices; `92,264` expenses; `601,497` CRM events with `VIP_CORP_001` = `45.03%`; `1,943` Wave 1+2 survey responses; `5,600` project-month profitability rows totaling `€354.42M` net revenue; `1,200` leak-free churn feature rows with `40` quarterly churners; `19,156` anonymized Gold comments; `1,681` DQ audit rows with `0 FAIL`).
- **Idempotency verification (`2026-07-19`):** Ran full single-day incremental pipeline twice — bit-exact row count match across all **38/38 Delta tables**.
- **Streamlit 200-day `AppTest`:** `5` tabs, `24` metrics, `0` exceptions on the full 200-day dataset.

---

## PR #9 — `feat/reporting-dashboard` (`9bb4da0` / merge `9f55ad5`, 2026-12-03)

Completed **Phase 5 — Reporting Layer (Streamlit + DuckDB `delta_scan`)** with all 4 required business & DQ views plus a curated anonymized Gold comments table so the dashboard never queries operational Silver or Bronze tables.

### Added

- **`reporting/views.py`**: Modular Plotly interactive views and pure testable transformation helpers covering all 4 required tabs (`1. Finance & Profitability`, `2. HR, Attrition & eNPS`, `3. CRM Engagement`, `4. Pipeline & DQ Health`) with interactive filters, KPI cards, and inline KPI formula definitions.
- **Anonymized Gold survey comments (`gold/gold_hr_survey_comments` in `spark_jobs/gold/build_hr_enps_analytics.py`)**: Materializes non-empty written comments enriched with point-in-time cohort attributes (`department`, `seniority_level`, `work_mode`, `survey_wave`, `enps_category`) without PII (`full_name` omitted), enabling filterable written comments in Tab 2 while strictly preserving Gold-only Medallion isolation.
- **`reporting/db.py` Quarantine DuckDB Helpers**: Added `read_quarantine_daily_counts()` and `read_quarantine_reason_breakdown()` (`UNNEST(dq_reasons)` across all `silver_quarantine/*` Delta tables) for Tab 4's ingestion-vs-quarantine and failure-rule visualizations.
- **`tests/test_reporting.py`**: Unit tests covering project profitability rollups, `compa_ratio` bucketing, `VIP_CORP_001` traffic share, daily ingested vs. quarantined aggregation, and a static guardrail asserting `reporting/` never reads `bronze/*` or operational `silver/*`.

### Changed

- **`reporting/app.py`**: Upgraded the Home / Overview dashboard (KPI summary + 6 Gold tables + `dq_audit_results` + quarantine inventory), added `@st.cache_data(ttl=60)` caching with sidebar Refresh Data Cache button, wired all 4 interactive tabs, and migrated to Streamlit's non-deprecated `width="stretch"` API.

### Verified

- Headless Streamlit `AppTest` in `reporting` container: `5` tabs, `24` KPI metrics, `0` exceptions, `0` deprecation warnings; DuckDB verified `7,326` curated Gold comments and `6,771` unnested quarantine rule entries.
- Live browser verification on `http://localhost:8501`: all 5 tabs, 16 Plotly charts, filterable written comments (`7,326` comments), and DQ Audit Log Explorer (`632` checks, `97.3%` pass rate, `0` FAILs) rendered cleanly.
- `ruff check .` + `ruff format --check .` clean (`48` files), `docker compose config --quiet` OK, `tests/test_gold_marts.py` HR comments check & `tests/test_reporting.py` verified.

---

## PR #8 — `feat/gold-marts` (`55b6bc4` / merge `0a2e7ca`, 2026-12-03)

Completed **Phase 4 — Gold Layer (all 5 Analytics & ML Data Marts)**, full Airflow DAG wiring, strict Gold DQ Gate enforcement, and unit/live verification.

### Added

- **`spark_jobs/gold/build_project_profitability.py` (`gold/gold_project_profitability`)**: Monthly project profitability mart at grain `(project_id, year_month)` with pre-aggregated invoices and timesheets (zero fan-out), true point-in-time SCD Type 2 labor cost (`work_date >= valid_from AND work_date < valid_to`), negative credit note preservation, safe `NULL` division on `gross_margin_pct`, and hard `scd2_point_in_time_match` DQ check.
- **`spark_jobs/gold/build_department_finance.py` (`gold/gold_department_finance`)**: Departmental spend and utilization mart at grain `(department, category, year_month)` with `total_expense_eur`, `expense_count`, active end-of-month `headcount`, and point-in-time SCD2 `billable_utilization_pct` using exact weekday calendar capacity.
- **`spark_jobs/gold/build_client_engagement.py` (`gold/gold_client_engagement`)**: Daily CRM engagement mart at grain `(client_id, client_tier, event_type, event_date)` with `event_count`, `avg_api_latency_ms`, case-insensitive `critical_ticket_count`, `pipeline_arr_delta_eur`, and AQE enabled for `VIP_CORP_001` skew.
- **`spark_jobs/gold/build_hr_enps_analytics.py` (`gold/gold_hr_enps_analytics`)**: Cohort HR & eNPS mart at grain `(department, seniority_level, work_mode, survey_wave)` with canonical eNPS (`(% Promoters - % Detractors) * 100`), fixed-schema conditional averages for all 9 Likert drivers (`Q02`–`Q10`), `voluntary_attrition_rate` / `involuntary_attrition_rate`, and graceful empty-schema handling for pre-Wave 1 dates (Days 1–8).
- **`spark_jobs/gold/build_employee_churn_features.py` (`gold/gold_employee_churn_features`)**: Leak-free point-in-time ML feature table at grain `emp_id` frozen at Day 17 (`2026-01-17`, or `min(batch_date, cutoff_date)`), computing exact peer-median `compa_ratio`, `tenure_years`, `months_since_promotion`, early `avg_daily_hours` & `weekend_work_days`, Wave 1 `enps_score` & `q02_score`..`q10_score`, and strictly future target `churned_within_quarter` (`0`/`1`, 90-day horizon).
- **`tests/test_gold_marts.py`**: Comprehensive PySpark test suite verifying point-in-time SCD2 rate changes, zero fan-out, credit note safe division, departmental transfer utilization, CRM skew metrics, pre-wave empty handling, strict zero feature leakage past Day 17, and `run_gold_gate(..., strict=True)`.

### Changed

- **`dags/medallion_daily_dag.py`**: Replaced all 5 `EmptyOperator` Gold placeholders with parallel `BashOperator` `spark-submit` tasks, enabled `--strict` on `dq_gold_gate`, and updated `refresh_reporting_layer` to verify `_delta_log` presence for `dq/dq_audit_results` and all 5 Gold tables.
- **`dq/run_gate.py`**: Added `not_null_cols` enforcement on core Gold metrics across all 5 marts and `allow_empty: True` on `gold_hr_enps_analytics` so pre-Wave 1 daily backfills (Days 1–8) pass `dq_gold_gate --strict` cleanly.

### Verified

- Docker `pytest`: `tests/test_gold_marts.py` + `tests/test_dq_gate.py` (**8/8 PASSED** in `96.22s`).
- Live 14-day Lakehouse (`2026-01-14`): all 5 Gold marts built in `57.83s` (`800` / `42` / `13,225` / `87` / `1,200` rows), exact Silver-to-Gold reconciliation (`82,943.75` billable hours, `6,552` expenses, `42,507` CRM events, `742` survey respondents, `1,200` employees), strict `dq_gold_gate` **38/38 PASS**, DuckDB `delta_scan` connectivity verified across all 5 Gold tables in the `reporting` container, Airflow DAG validated (`23` tasks, 0 `todo` placeholders), and `ruff check` + `ruff format --check` clean.

---

## PR #7 — `feat/hardening-bugfixes-perf` (`00cf212` / merge `f951a62`, 2026-11-26)

Full codebase hardening pass addressing concurrency, backfill safety, data quality completeness, Delta schema evolution, Docker/Airflow reliability, and Spark execution performance.

### Fixed

- **Concurrency-safe DQ audit writes (`dq/framework.py`)**: Replaced the non-atomic `DELETE` + `APPEND` sequence in `write_audit_results()` with an atomic Delta `MERGE` keyed on `(batch_date, layer, table_name, check_name)`, with input deduplication and exponential backoff + PID-jittered retries on Delta optimistic concurrency conflicts (`ConcurrentAppendException`, `ConcurrentDeleteReadException`, `MetadataChangedException`, `ProtocolChangedException`). Also removed unused `_escape_sql_literal`.
- **SCD2 & FX earlier-date re-run truncation (`spark_jobs/silver/transform_employees_scd2.py`, `spark_jobs/silver/transform_fx_rates.py`)**: Computed `effective_end_date = max(batch_date, max(_batch_date) in Bronze)` so re-running an earlier historical date in Airflow or manual recovery never wipes newer SCD2 employee versions or newer daily FX rates. Added regex-guarded ISO date parsing (`^\d{4}-\d{2}-\d{2}$`) to prevent malformed date crashes under ANSI mode.
- **Quarantine additive schema evolution (`spark_jobs/common/io.py`)**: Added opt-in `merge_schema: bool = False` to `write_delta_partition()` and enabled `merge_schema=True` in `write_quarantine()` so adding diagnostic/lineage columns to `silver_quarantine/*` tables evolves Delta schemas cleanly across existing partitions while main Bronze/Silver contract tables remain strict.
- **Silver CRM Events validation & skew parity (`spark_jobs/silver/transform_crm_events.py`)**:
  - Moved the broadcast `silver_clients` lookup (with `_client_matched` sentinel) before the quarantine split so `orphan_client_id` rows are quarantined instead of leaking into Silver with `NULL` client metadata.
  - Added `invalid_payload_json` quarantine validation via `MapType(StringType(), StringType())` parsing.
  - Upgraded `event_id` deduplication tie-breaking to deterministic `(event_timestamp DESC, _ingested_at DESC, payload_raw ASC NULLS LAST)`.
  - Explicitly disabled AQE/skewJoin when `skew_strategy="sort_merge"` is invoked programmatically in the same SparkSession.
  - Added 3 extra job-level DQ checks (`non_empty_partition`, `not_null_client_id`, `not_null_event_timestamp`).
- **Silver Surveys strictness & wave parsing (`spark_jobs/silver/transform_surveys.py`)**:
  - Replaced fragile `element_at(split(survey_id, '-'), 3)` with `derive_survey_wave()` (`^SRV-\d{8}-(\d+)-` regex with date-based fallback so Wave 1/Wave 2 derivation never returns `NULL` or throws).
  - Quarantined `missing_prompt_text` in `silver_survey_questions`, added deterministic secondary dedup ordering, and logged `non_empty_partition` + `quarantine_ratio`.
  - Preserved raw `_raw_submitted_at` strings in `silver_quarantine/survey_responses` for debugging malformed timestamps.
  - Quarantined `missing_emp_id` and `invalid_submitted_at` on exploded answers (`silver_survey_answers`) so answers from quarantined parent surveys cannot leak into Silver; added `_question_matched` sentinel, deterministic 3-column dedup ordering, `_ingested_at`/`_source_file` lineage in quarantine, and `not_null` checks on `emp_id`, `submitted_at`, `question_id`, and `numeric_score`.
- **Silver Expenses near-duplicate tie-breaker (`spark_jobs/silver/transform_invoices_expenses.py`)**: Updated `exp_id` deduplication to rank valid positive-amount rows before `amount ASC` (matching `transform_timesheets.py`) so a corrupt duplicate does not shadow a valid record.
- **Centralized Silver DQ gate completeness (`dq/run_gate.py`)**: Added `gate_freshness_rate_date` on `silver_fx_rates_daily` (verifies `rate_date == batch_date` exists) and added `not_null_cols` enforcement for `silver_crm_events` (`client_id`, `event_timestamp`), `silver_survey_responses` (`emp_id`, `submitted_at`), and `silver_survey_answers` (`numeric_score`), expanding the strict Silver gate from 50 to **56 mandatory checks**.
- **Docker, Airflow & R2 defaults (`docker-compose.yml`, `docker/airflow/Dockerfile`, `scripts/download_data.py`, `dags/medallion_daily_dag.py`)**:
  - Added `umask 000` to `spark-master` (matching `spark-worker` and `spark-history`) to prevent cross-container Delta write permission errors.
  - Set `spark.driver.bindAddress 0.0.0.0` in `docker/airflow/Dockerfile` for reliable client-mode `spark-submit` from Airflow containers.
  - Updated fallback `R2_PREFIX` from `course-2026` to `course-2026/archives` in `docker-compose.yml` and `scripts/download_data.py`.
  - Updated the stale top docstring in `dags/medallion_daily_dag.py` to accurately reflect all 8 wired Silver tasks.

### Performance

- **Delta snapshot metadata parallelism (`spark_jobs/common/spark_session.py`)**: Configured `spark.databricks.delta.snapshotPartitions` to match `spark.sql.shuffle.partitions` (default `8` instead of Delta's default `50`), significantly reducing per-transaction metadata task overhead on local/Docker clusters.
- **Eliminated redundant Bronze scans (`spark_jobs/silver/transform_*.py`)**: Persisted evaluated/deduplicated DataFrames with `try ... finally: unpersist()` and read post-write persisted quarantine tables instead of lazily re-scanning uncached Bronze inputs during quarantine writes and DQ counts across `transform_employees_scd2`, `transform_fx_rates`, `transform_projects`, `transform_timesheets`, `transform_invoices_expenses`, `transform_crm_events`, and `transform_surveys`.

### Testing & Verification

- Added `tests/test_hardening_regressions.py` (5 comprehensive end-to-end regression tests covering atomic MERGE audit dedup, SCD2/FX earlier-date re-run preservation & stale FX gate detection, expenses valid-first tie-breaker, CRM orphan/invalid-JSON/sort-merge parity, and Surveys `missing_prompt_text`/Wave 2 fallback/parent-leak quarantine).
- Extended `tests/test_common_io.py` with additive schema evolution test coverage for `write_quarantine()`.
- Verified live on the 14-day Lakehouse (`2026-01-01` – `2026-01-14`): all 7 updated Silver jobs (`174.32s` total), live `2026-01-01` earlier-date re-run preserving all `1,204` SCD2 versions & `84` FX rows (`33.05s`), strict Silver DQ gate **56/56 PASS** (`31.61s`), `dq_audit_results` (`105/105` distinct PKs, `0` Silver FAILs), `umask 0000` on `spark-master`, Airflow DAG import (`23` tasks), and exact `SANITY_CHECKS.md` counts across all 11 Silver tables.

---

## Merged Pull Requests (History)

### PR #6 — `feat/silver-crm-surveys` (`4eb100a` / merge `472bfcf`, 2026-11-26)
- Implemented `silver_crm_events` (20 polymorphic JSON payload fields, broadcast + AQE skew mitigation for `VIP_CORP_001` = 45.05% of traffic) and `silver_survey_questions` / `silver_survey_responses` / `silver_survey_answers` (`explode()`, score bounds quarantine, `has_written_comment`).
- Wired CRM & Surveys into `dags/medallion_daily_dag.py`, promoted all 11 Silver tables to mandatory in `dq/run_gate.py`, and documented real 14-day Spark UI skew metrics & screenshots (`docs/images/crm_skew_baseline.png`, `docs/images/crm_skew_optimized.png`) in `docs/architecture.md`.

### PR #5 — `feat/dq-gates-airflow-umask` (`9965f1f` / merge `52d78ae`, 2026-11-26)
- Added `umask 000` on `spark-worker`/`spark-history`, centralized `dq/run_gate.py` (`bronze`, `silver`, `gold`), check-level audit scoping in `dq/framework.py`, `_spark_submit_cmd` & `test -s` sensor in `dags/medallion_daily_dag.py`, and `tests/test_dq_gate.py`.

### PR #4 — `feat/silver-wave2-facts` (`9c0a559` / merge `75697a2`, 2026-11-26)
- Implemented `silver_timesheets` (dedup, quarantine, zombie timesheet detection), `silver_invoices` (dual ISO/`DD.MM.YYYY` dates, `left_anti` orphan quarantine, credit notes, FX→EUR), `silver_expenses`, and `tests/test_silver_wave2.py`.

### PR #3 — `feat/silver-hr-scd2` (`569f892` / merge `34cc68c`, 2026-11-26)
- Implemented `silver_employees_scd2` (`[valid_from, valid_to)` half-open intervals, `9999-12-31` sentinel), `silver_projects`, `silver_fx_rates_daily` (calendar spine + LOCF weekend fill), `snapshotPartitions=2` in `tests/conftest.py`, and `tests/test_silver_wave1.py`.

### PR #2 — `feat/phase-1-bronze` (`d7e64da` / merge `936b3c2`, 2026-11-26)
- Implemented all 10 Bronze ingestion jobs (`ingest_reference.py`, `ingest_hr.py`, `ingest_finance.py`, `ingest_crm_surveys.py`), wired Bronze tasks & `sense_landing_files` in `dags/medallion_daily_dag.py`, and added `tests/test_bronze_pipelines.py`.

### PR #1 — `feat/phase-0-contracts-helpers` (`c5c173b` / merge `48921e9`, 2026-11-26)
- Added shared I/O helpers (`spark_jobs/common/io.py`), extended `dq/framework.py` and `dq/checks.py`, locked data contracts in `docs/architecture.md`, refactored `clients` pipeline, fixed `PATH` in `docker/spark/Dockerfile`, and added `tests/test_common_io.py` & `tests/test_dq_checks.py`.
