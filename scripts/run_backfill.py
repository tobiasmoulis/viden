"""Reusable single-JVM Medallion backfill & idempotency verification runner.

Supports two execution modes:
- `--mode bulk` (default): Fast historical backfill over `[start_date, end_date]` using
  Spark native Hive partition discovery for Bronze and range-partitioned Silver transforms,
  reusing the exact production Bronze/Silver/Gold schemas, rules, and strict DQ gates.
- `--mode daily`: Day-by-day incremental execution invoking each job's single-day `run()`
  entrypoint across `[start_date, end_date]` (ideal for incremental drops & 70-day holdout).

Optionally pass `--verify-idempotency-date YYYY-MM-DD` to execute the full single-day
incremental pipeline twice on that date and assert bit-exact row-count equality across
every Bronze, Silver, Quarantine, Gold, and `dq_audit_results` Delta table.
"""

from __future__ import annotations

import argparse
import time
import uuid
from datetime import date, timedelta
from pathlib import Path

from delta.tables import DeltaTable
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DateType, StringType, StructField, StructType, TimestampType

from dq.checks import check_quarantine_ratio
from dq.framework import DQCheckResult, write_audit_results
from dq.run_gate import run_bronze_gate, run_gold_gate, run_silver_gate
from spark_jobs.bronze import (
    ingest_clients,
    ingest_crm_surveys,
    ingest_finance,
    ingest_hr,
    ingest_reference,
)
from spark_jobs.bronze.ingest_crm_surveys import (
    CRM_EVENTS_RAW_SCHEMA,
    EMPLOYEE_SURVEYS_RAW_SCHEMA,
)
from spark_jobs.bronze.ingest_finance import (
    EXPENSES_RAW_SCHEMA,
    FX_RATES_RAW_SCHEMA,
    INVOICES_RAW_SCHEMA,
)
from spark_jobs.bronze.ingest_hr import EMPLOYEES_RAW_SCHEMA, TIMESHEETS_RAW_SCHEMA
from spark_jobs.common.io import (
    landing_partition_path,
    parse_batch_date,
    path_exists,
    write_delta_partition_range,
)
from spark_jobs.common.spark_session import (
    get_lakehouse_root,
    get_landing_root,
    get_spark_session,
    join_path,
)
from spark_jobs.gold import (
    build_client_engagement,
    build_department_finance,
    build_employee_churn_features,
    build_hr_enps_analytics,
    build_project_profitability,
)
from spark_jobs.silver import (
    transform_clients,
    transform_crm_events,
    transform_employees_scd2,
    transform_fx_rates,
    transform_invoices_expenses,
    transform_projects,
    transform_surveys,
    transform_timesheets,
)

DAILY_BRONZE_SPECS: tuple[tuple[str, str, str, StructType, dict[str, str]], ...] = (
    ("employees", "part-000.csv", "csv", EMPLOYEES_RAW_SCHEMA, {"header": "true"}),
    ("timesheets", "part-000.parquet", "parquet", TIMESHEETS_RAW_SCHEMA, {}),
    ("fx_rates", "part-000.json", "json", FX_RATES_RAW_SCHEMA, {"multiLine": "true"}),
    ("invoices", "part-000.jsonl", "json", INVOICES_RAW_SCHEMA, {}),
    ("expenses", "part-000.csv", "csv", EXPENSES_RAW_SCHEMA, {"header": "true"}),
    ("crm_events", "part-000.jsonl", "json", CRM_EVENTS_RAW_SCHEMA, {}),
    ("employee_surveys", "part-000.jsonl", "json", EMPLOYEE_SURVEYS_RAW_SCHEMA, {}),
)

ALL_LAKEHOUSE_TABLES: tuple[str, ...] = (
    "bronze/clients",
    "bronze/projects",
    "bronze/survey_questions",
    "bronze/employees",
    "bronze/timesheets",
    "bronze/fx_rates",
    "bronze/invoices",
    "bronze/expenses",
    "bronze/crm_events",
    "bronze/employee_surveys",
    "silver/silver_clients",
    "silver/silver_projects",
    "silver/silver_survey_questions",
    "silver/silver_employees_scd2",
    "silver/silver_fx_rates_daily",
    "silver/silver_timesheets",
    "silver/silver_invoices",
    "silver/silver_expenses",
    "silver/silver_crm_events",
    "silver/silver_survey_responses",
    "silver/silver_survey_answers",
    "silver_quarantine/clients",
    "silver_quarantine/employees",
    "silver_quarantine/projects",
    "silver_quarantine/timesheets",
    "silver_quarantine/invoices",
    "silver_quarantine/expenses",
    "silver_quarantine/crm_events",
    "silver_quarantine/survey_questions",
    "silver_quarantine/survey_responses",
    "silver_quarantine/survey_answers",
    "gold/gold_project_profitability",
    "gold/gold_department_finance",
    "gold/gold_client_engagement",
    "gold/gold_hr_enps_analytics",
    "gold/gold_employee_churn_features",
    "gold/gold_hr_survey_comments",
    "dq/dq_audit_results",
)


def _date_range(start: date, end: date) -> list[date]:
    days = (end - start).days + 1
    return [start + timedelta(days=i) for i in range(days)]


def _bulk_ingest_daily_bronze(
    spark: SparkSession,
    *,
    start_date: date,
    end_date: date,
    landing_root: str,
    lakehouse_root: str,
) -> None:
    """Ingest all 7 daily Bronze datasets across `[start_date, end_date]` in vectorized passes."""
    dates = _date_range(start_date, end_date)
    start_iso = start_date.isoformat()
    end_iso = end_date.isoformat()

    for dataset, filename, file_format, raw_schema, options in DAILY_BRONZE_SPECS:
        t0 = time.perf_counter()
        existing_files = [
            p
            for d in dates
            if path_exists(spark, p := landing_partition_path(landing_root, dataset, d, filename))
        ]
        target_path = join_path(lakehouse_root, "bronze", dataset)

        if not existing_files:
            empty_schema = StructType(
                [
                    *raw_schema.fields,
                    StructField("_batch_date", DateType(), True),
                    StructField("_ingested_at", TimestampType(), True),
                    StructField("_source_file", StringType(), True),
                ]
            )
            empty_df = spark.createDataFrame([], schema=empty_schema)
            write_delta_partition_range(spark, empty_df, target_path, start_iso, end_iso)
            print(f"[BRONZE BULK] {dataset}: 0 files ({time.perf_counter() - t0:.2f}s)")
            continue

        reader = spark.read.format(file_format).schema(raw_schema)
        for k, v in options.items():
            reader = reader.option(k, v)
        raw_df = reader.load(existing_files)

        source_file_col = F.input_file_name()
        bronze_df = (
            raw_df.withColumn(
                "_batch_date",
                F.to_date(F.regexp_extract(source_file_col, r"date=(\d{4}-\d{2}-\d{2})", 1)),
            )
            .withColumn("_ingested_at", F.current_timestamp())
            .withColumn("_source_file", source_file_col)
        )
        if "date" in bronze_df.columns:
            bronze_df = bronze_df.drop("date")
        write_delta_partition_range(spark, bronze_df, target_path, start_iso, end_iso)
        print(
            f"[BRONZE BULK] {dataset}: {len(existing_files)} partitions "
            f"({time.perf_counter() - t0:.2f}s)"
        )


def _record_daily_quarantine_ratios(
    spark: SparkSession,
    *,
    lakehouse_root: str,
    start_iso: str,
    end_iso: str,
    run_id: str,
) -> None:
    """Persist per-day Silver `quarantine_ratio` audit rows across the full backfill range."""
    audit_path = join_path(lakehouse_root, "dq", "dq_audit_results")
    date_filter = (F.col("_batch_date") >= F.to_date(F.lit(start_iso))) & (
        F.col("_batch_date") <= F.to_date(F.lit(end_iso))
    )
    table_pairs = (
        ("silver_timesheets", "timesheets"),
        ("silver_invoices", "invoices"),
        ("silver_expenses", "expenses"),
        ("silver_crm_events", "crm_events"),
    )
    audit_rows: list[DQCheckResult] = []
    for silver_tbl, q_tbl in table_pairs:
        s_path = join_path(lakehouse_root, "silver", silver_tbl)
        q_path = join_path(lakehouse_root, "silver_quarantine", q_tbl)
        valid_by_day = {
            r["_batch_date"]: int(r["cnt"])
            for r in spark.read.format("delta")
            .load(s_path)
            .filter(date_filter)
            .groupBy("_batch_date")
            .agg(F.count(F.lit(1)).alias("cnt"))
            .collect()
        }
        q_by_day = (
            {
                r["_batch_date"]: int(r["cnt"])
                for r in spark.read.format("delta")
                .load(q_path)
                .filter(date_filter)
                .groupBy("_batch_date")
                .agg(F.count(F.lit(1)).alias("cnt"))
                .collect()
            }
            if DeltaTable.isDeltaTable(spark, q_path)
            else {}
        )
        for day in sorted(set(valid_by_day) | set(q_by_day)):
            audit_rows.append(
                check_quarantine_ratio(
                    valid_count=valid_by_day.get(day, 0),
                    quarantined_count=q_by_day.get(day, 0),
                    max_ratio=0.08,
                    run_id=run_id,
                    batch_date=day,
                    layer="silver",
                    table_name=silver_tbl,
                    severity="WARN",
                )
            )
    if audit_rows:
        write_audit_results(spark, audit_rows, audit_path)
        print(f"[AUDIT BULK] Recorded {len(audit_rows)} daily quarantine_ratio rows.")


def run_single_day(
    spark: SparkSession,
    *,
    batch_date: str,
    landing_root: str,
    lakehouse_root: str,
    run_id: str,
    run_gold: bool = True,
) -> None:
    """Execute the full daily Medallion pipeline for a single `batch_date`."""
    # Bronze
    ingest_clients.ingest_clients(
        spark, batch_date, landing_root=landing_root, lakehouse_root=lakehouse_root
    )
    ingest_reference.run(
        spark, batch_date, landing_root=landing_root, lakehouse_root=lakehouse_root
    )
    ingest_hr.run(spark, batch_date, landing_root=landing_root, lakehouse_root=lakehouse_root)
    ingest_finance.run(spark, batch_date, landing_root=landing_root, lakehouse_root=lakehouse_root)
    ingest_crm_surveys.run(
        spark, batch_date, landing_root=landing_root, lakehouse_root=lakehouse_root
    )
    run_bronze_gate(spark, batch_date, lakehouse_root=lakehouse_root, run_id=run_id)

    # Silver dimensions & FX
    transform_clients.transform_clients(
        spark, batch_date, lakehouse_root=lakehouse_root, run_id=run_id
    )
    transform_projects.run(spark, batch_date, lakehouse_root=lakehouse_root, run_id=run_id)
    transform_employees_scd2.run(spark, batch_date, lakehouse_root=lakehouse_root, run_id=run_id)
    transform_fx_rates.run(spark, batch_date, lakehouse_root=lakehouse_root, run_id=run_id)

    # Silver facts & surveys
    transform_timesheets.run(spark, batch_date, lakehouse_root=lakehouse_root, run_id=run_id)
    transform_invoices_expenses.run(spark, batch_date, lakehouse_root=lakehouse_root, run_id=run_id)
    transform_crm_events.run(spark, batch_date, lakehouse_root=lakehouse_root, run_id=run_id)
    transform_surveys.run(spark, batch_date, lakehouse_root=lakehouse_root, run_id=run_id)
    run_silver_gate(spark, batch_date, lakehouse_root=lakehouse_root, run_id=run_id, strict=True)

    # Gold marts & strict Gold gate
    if run_gold:
        build_project_profitability.run(
            spark, batch_date, lakehouse_root=lakehouse_root, run_id=run_id
        )
        build_department_finance.run(
            spark, batch_date, lakehouse_root=lakehouse_root, run_id=run_id
        )
        build_client_engagement.run(spark, batch_date, lakehouse_root=lakehouse_root, run_id=run_id)
        build_hr_enps_analytics.run(spark, batch_date, lakehouse_root=lakehouse_root, run_id=run_id)
        build_employee_churn_features.run(
            spark, batch_date, lakehouse_root=lakehouse_root, run_id=run_id
        )
        run_gold_gate(spark, batch_date, lakehouse_root=lakehouse_root, run_id=run_id, strict=True)


def run_bulk_backfill(
    spark: SparkSession,
    *,
    start_date: date,
    end_date: date,
    landing_root: str,
    lakehouse_root: str,
    run_id: str,
) -> None:
    """Execute fast vectorized historical backfill over `[start_date, end_date]`."""
    start_iso = start_date.isoformat()
    end_iso = end_date.isoformat()
    t_total = time.perf_counter()

    # 1. Bronze (3 reference + 7 vectorized daily)
    ingest_clients.ingest_clients(
        spark, end_iso, landing_root=landing_root, lakehouse_root=lakehouse_root
    )
    ingest_reference.run(spark, end_iso, landing_root=landing_root, lakehouse_root=lakehouse_root)
    _bulk_ingest_daily_bronze(
        spark,
        start_date=start_date,
        end_date=end_date,
        landing_root=landing_root,
        lakehouse_root=lakehouse_root,
    )
    run_bronze_gate(spark, end_iso, lakehouse_root=lakehouse_root, run_id=run_id)

    # 2. Silver dimensions & FX (full history through end_date)
    t_s = time.perf_counter()
    transform_clients.transform_clients(
        spark, end_iso, lakehouse_root=lakehouse_root, run_id=run_id
    )
    transform_projects.run(spark, end_iso, lakehouse_root=lakehouse_root, run_id=run_id)
    transform_employees_scd2.run(spark, end_iso, lakehouse_root=lakehouse_root, run_id=run_id)
    transform_fx_rates.run(spark, end_iso, lakehouse_root=lakehouse_root, run_id=run_id)
    transform_surveys.transform_survey_questions(
        spark, end_iso, lakehouse_root=lakehouse_root, run_id=run_id
    )
    print(f"[SILVER DIMS+FX] Complete in {time.perf_counter() - t_s:.2f}s")

    # 3. Silver daily facts vectorized over [start_iso, end_iso]
    t_f = time.perf_counter()
    transform_timesheets.transform_timesheets(
        spark, end_iso, lakehouse_root=lakehouse_root, run_id=run_id, start_batch_date=start_iso
    )
    transform_invoices_expenses.transform_invoices(
        spark, end_iso, lakehouse_root=lakehouse_root, run_id=run_id, start_batch_date=start_iso
    )
    transform_invoices_expenses.transform_expenses(
        spark, end_iso, lakehouse_root=lakehouse_root, run_id=run_id, start_batch_date=start_iso
    )
    transform_crm_events.transform_crm_events(
        spark, end_iso, lakehouse_root=lakehouse_root, run_id=run_id, start_batch_date=start_iso
    )
    _record_daily_quarantine_ratios(
        spark,
        lakehouse_root=lakehouse_root,
        start_iso=start_iso,
        end_iso=end_iso,
        run_id=run_id,
    )
    print(f"[SILVER FACTS BULK] Complete in {time.perf_counter() - t_f:.2f}s")

    # 4. Silver pulse surveys (exact per-day transform on all active survey pulse dates)
    t_srv = time.perf_counter()
    srv_bronze_path = join_path(lakehouse_root, "bronze", "employee_surveys")
    survey_dates = [
        r["_batch_date"].isoformat()
        for r in spark.read.format("delta")
        .load(srv_bronze_path)
        .filter(
            (F.col("_batch_date") >= F.to_date(F.lit(start_iso)))
            & (F.col("_batch_date") <= F.to_date(F.lit(end_iso)))
        )
        .select("_batch_date")
        .distinct()
        .orderBy("_batch_date")
        .collect()
    ]
    for s_date in survey_dates:
        transform_surveys.transform_surveys(
            spark, s_date, lakehouse_root=lakehouse_root, run_id=run_id
        )
    if end_iso not in survey_dates:
        transform_surveys.transform_surveys(
            spark, end_iso, lakehouse_root=lakehouse_root, run_id=run_id
        )
    print(f"[SILVER SURVEYS] {len(survey_dates)} pulse days in {time.perf_counter() - t_srv:.2f}s")

    # 5. Strict Silver DQ Gate
    run_silver_gate(spark, end_iso, lakehouse_root=lakehouse_root, run_id=run_id, strict=True)

    # 6. All 5 Gold marts (+ anonymized Gold comments) & strict Gold DQ Gate
    t_g = time.perf_counter()
    build_project_profitability.run(spark, end_iso, lakehouse_root=lakehouse_root, run_id=run_id)
    build_department_finance.run(spark, end_iso, lakehouse_root=lakehouse_root, run_id=run_id)
    build_client_engagement.run(spark, end_iso, lakehouse_root=lakehouse_root, run_id=run_id)
    build_hr_enps_analytics.run(spark, end_iso, lakehouse_root=lakehouse_root, run_id=run_id)
    build_employee_churn_features.run(spark, end_iso, lakehouse_root=lakehouse_root, run_id=run_id)
    run_gold_gate(spark, end_iso, lakehouse_root=lakehouse_root, run_id=run_id, strict=True)
    print(f"[GOLD + STRICT GATE] Complete in {time.perf_counter() - t_g:.2f}s")
    print(f"[BACKFILL COMPLETE] {start_iso}..{end_iso} in {time.perf_counter() - t_total:.2f}s")


def collect_table_counts(spark: SparkSession, lakehouse_root: str) -> dict[str, int]:
    """Return exact row counts for every existing Delta table in the Lakehouse."""
    counts: dict[str, int] = {}
    for rel in ALL_LAKEHOUSE_TABLES:
        path = join_path(lakehouse_root, rel)
        if DeltaTable.isDeltaTable(spark, path):
            counts[rel] = spark.read.format("delta").load(path).count()
    return counts


def verify_idempotency(
    spark: SparkSession,
    *,
    batch_date: str,
    landing_root: str,
    lakehouse_root: str,
) -> dict[str, int]:
    """Run the exact daily Medallion pipeline twice for `batch_date` and assert exact equality."""
    iso_date = parse_batch_date(batch_date).isoformat()
    print(f"[IDEMPOTENCY] Pass 1 for {iso_date}...")
    run_single_day(
        spark,
        batch_date=iso_date,
        landing_root=landing_root,
        lakehouse_root=lakehouse_root,
        run_id=f"idempotency-pass1-{iso_date}",
    )
    counts_1 = collect_table_counts(spark, lakehouse_root)

    print(f"[IDEMPOTENCY] Pass 2 for {iso_date}...")
    run_single_day(
        spark,
        batch_date=iso_date,
        landing_root=landing_root,
        lakehouse_root=lakehouse_root,
        run_id=f"idempotency-pass2-{iso_date}",
    )
    counts_2 = collect_table_counts(spark, lakehouse_root)

    diffs = {
        k: (counts_1.get(k), counts_2.get(k))
        for k in sorted(set(counts_1) | set(counts_2))
        if counts_1.get(k) != counts_2.get(k)
    }
    if diffs:
        raise AssertionError(f"Idempotency check failed for {iso_date}: diffs={diffs}")

    print(f"[IDEMPOTENCY] PASSED — exact count match across all {len(counts_2)} Delta tables!")
    return counts_2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Medallion Lakehouse backfill.")
    parser.add_argument("--start-date", required=True, help="Backfill start date (YYYY-MM-DD).")
    parser.add_argument("--end-date", required=True, help="Backfill end date (YYYY-MM-DD).")
    parser.add_argument(
        "--mode",
        choices=("bulk", "daily"),
        default="bulk",
        help="Execution mode: vectorized `bulk` or incremental `daily` loop.",
    )
    parser.add_argument("--landing-root", default=None, help="Override Landing Zone root path.")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    parser.add_argument(
        "--verify-idempotency-date",
        default=None,
        help="Optional date (YYYY-MM-DD) to run twice via daily pipeline & verify zero drift.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = parse_batch_date(args.start_date)
    end = parse_batch_date(args.end_date)
    if start > end:
        raise ValueError(f"start-date ({start}) must be <= end-date ({end})")

    resolved_landing = get_landing_root(args.landing_root)
    resolved_lakehouse = get_lakehouse_root(args.lakehouse_root)
    resolved_run_id = (
        args.run_id or f"backfill-{args.mode}-{start.isoformat()}-{uuid.uuid4().hex[:6]}"
    )

    if not Path(resolved_landing).exists():
        raise FileNotFoundError(f"Landing root not found: {resolved_landing}")

    spark = get_spark_session(f"medallion-backfill-{args.mode}")
    try:
        if args.mode == "bulk":
            run_bulk_backfill(
                spark,
                start_date=start,
                end_date=end,
                landing_root=resolved_landing,
                lakehouse_root=resolved_lakehouse,
                run_id=resolved_run_id,
            )
        else:
            dates = _date_range(start, end)
            for idx, d in enumerate(dates):
                iso = d.isoformat()
                run_single_day(
                    spark,
                    batch_date=iso,
                    landing_root=resolved_landing,
                    lakehouse_root=resolved_lakehouse,
                    run_id=f"{resolved_run_id}-{iso}",
                    run_gold=(idx == len(dates) - 1),
                )

        if args.verify_idempotency_date:
            verify_idempotency(
                spark,
                batch_date=args.verify_idempotency_date,
                landing_root=resolved_landing,
                lakehouse_root=resolved_lakehouse,
            )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
