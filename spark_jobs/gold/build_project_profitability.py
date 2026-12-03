"""Gold data mart builder for `gold_project_profitability`.

Grain / Primary Key: `(project_id, year_month)`.

Design guarantees (per `docs/architecture.md` §3.3 & §4 and `docs/SANITY_CHECKS.md` §2.2-2.3):
- Aggregates `silver_invoices` and `silver_timesheets` **separately** to `(project_id, year_month)`
  before joining so there is zero many-to-many fan-out.
- Computes `labor_cost_eur` strictly via point-in-time SCD Type 2 join:
  `ts.emp_id = emp.emp_id AND ts.work_date >= emp.valid_from AND ts.work_date < emp.valid_to`.
- Preserves negative credit notes in `credit_notes_eur` (`net_revenue_eur = invoiced_revenue_eur
  + credit_notes_eur`) and handles zero-revenue division safely (`gross_margin_pct = NULL`).
"""

from __future__ import annotations

import argparse
import uuid

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from dq.checks import (
    check_non_empty_partition,
    check_unique_key,
    check_zero_null_eur,
)
from dq.framework import (
    build_dq_result,
    check_expected_columns,
    check_not_null,
    enforce_dq_gate,
    write_audit_results,
)
from spark_jobs.common.io import parse_batch_date, write_delta_overwrite
from spark_jobs.common.spark_session import (
    get_lakehouse_root,
    get_spark_session,
    join_path,
)

GOLD_PROJECT_PROFITABILITY_COLUMNS = [
    "project_id",
    "client_id",
    "year_month",
    "budget_eur",
    "invoiced_revenue_eur",
    "credit_notes_eur",
    "net_revenue_eur",
    "billable_hours",
    "labor_cost_eur",
    "gross_margin_eur",
    "gross_margin_pct",
    "budget_utilization_pct",
    "_gold_updated_at",
]


def build_project_profitability(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
) -> DataFrame:
    """Build `gold/gold_project_profitability` idempotently up to `batch_date`."""
    iso_date = parse_batch_date(batch_date).isoformat()
    batch_lit = F.to_date(F.lit(iso_date))
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)
    resolved_run_id = run_id or f"gold-project-profitability-{iso_date}-{uuid.uuid4().hex[:8]}"

    projects_path = join_path(resolved_lakehouse, "silver", "silver_projects")
    invoices_path = join_path(resolved_lakehouse, "silver", "silver_invoices")
    timesheets_path = join_path(resolved_lakehouse, "silver", "silver_timesheets")
    employees_path = join_path(resolved_lakehouse, "silver", "silver_employees_scd2")
    target_path = join_path(resolved_lakehouse, "gold", "gold_project_profitability")
    audit_path = join_path(resolved_lakehouse, "dq", "dq_audit_results")

    # 1. Pre-aggregate invoices by `(project_id, year_month)` to prevent fan-out.
    invoices_df = (
        spark.read.format("delta")
        .load(invoices_path)
        .filter(F.col("_batch_date") <= batch_lit)
        .withColumn("year_month", F.date_format(F.col("issued_date"), "yyyy-MM"))
    )
    inv_monthly_df = invoices_df.groupBy("project_id", "year_month").agg(
        F.round(
            F.sum(F.when(~F.col("is_credit_note"), F.col("amount_eur")).otherwise(F.lit(0.0))),
            2,
        )
        .cast("double")
        .alias("invoiced_revenue_eur"),
        F.round(
            F.sum(F.when(F.col("is_credit_note"), F.col("amount_eur")).otherwise(F.lit(0.0))),
            2,
        )
        .cast("double")
        .alias("credit_notes_eur"),
        F.round(F.sum(F.col("net_amount_eur")), 2).cast("double").alias("net_revenue_eur"),
    )

    # 2. Point-in-time SCD2 join for timesheet labor cost, then pre-aggregate by `(project_id, ym)`.
    timesheets_df = (
        spark.read.format("delta")
        .load(timesheets_path)
        .filter(F.col("_batch_date") <= batch_lit)
        .select("ts_id", "emp_id", "project_id", "work_date", "hours")
    )
    employees_scd2_df = (
        spark.read.format("delta")
        .load(employees_path)
        .select(
            F.col("emp_id").alias("_emp_id"),
            F.col("hourly_rate_eur"),
            F.col("valid_from"),
            F.col("valid_to"),
        )
    )

    ts_enriched_df = timesheets_df.join(
        employees_scd2_df,
        (timesheets_df["emp_id"] == employees_scd2_df["_emp_id"])
        & (timesheets_df["work_date"] >= employees_scd2_df["valid_from"])
        & (timesheets_df["work_date"] < employees_scd2_df["valid_to"]),
        how="left",
    ).persist()

    try:
        total_ts_rows = ts_enriched_df.count()
        unmatched_scd2_rows = ts_enriched_df.filter(F.col("hourly_rate_eur").isNull()).count()

        ts_monthly_df = (
            ts_enriched_df.withColumn("year_month", F.date_format(F.col("work_date"), "yyyy-MM"))
            .groupBy("project_id", "year_month")
            .agg(
                F.round(F.sum(F.col("hours")), 2).cast("double").alias("billable_hours"),
                F.round(F.sum(F.col("hours") * F.col("hourly_rate_eur")), 2)
                .cast("double")
                .alias("labor_cost_eur"),
            )
        )

        # 3. Combine monthly revenue & labor cost, then enrich with project client/budget metadata.
        projects_dim_df = (
            spark.read.format("delta")
            .load(projects_path)
            .select("project_id", "client_id", "budget_eur")
        )

        combined_df = (
            inv_monthly_df.join(ts_monthly_df, on=["project_id", "year_month"], how="full_outer")
            .join(F.broadcast(projects_dim_df), on="project_id", how="left")
            .withColumn(
                "invoiced_revenue_eur",
                F.coalesce(F.col("invoiced_revenue_eur"), F.lit(0.0)).cast("double"),
            )
            .withColumn(
                "credit_notes_eur",
                F.coalesce(F.col("credit_notes_eur"), F.lit(0.0)).cast("double"),
            )
            .withColumn(
                "net_revenue_eur",
                F.coalesce(F.col("net_revenue_eur"), F.lit(0.0)).cast("double"),
            )
            .withColumn(
                "billable_hours",
                F.coalesce(F.col("billable_hours"), F.lit(0.0)).cast("double"),
            )
            .withColumn(
                "labor_cost_eur",
                F.coalesce(F.col("labor_cost_eur"), F.lit(0.0)).cast("double"),
            )
            .withColumn(
                "gross_margin_eur",
                F.round(F.col("net_revenue_eur") - F.col("labor_cost_eur"), 2).cast("double"),
            )
            .withColumn(
                "gross_margin_pct",
                F.when(
                    F.col("net_revenue_eur") != F.lit(0.0),
                    F.round(
                        (F.col("gross_margin_eur") / F.col("net_revenue_eur")) * F.lit(100.0),
                        2,
                    ),
                ).otherwise(F.lit(None).cast("double")),
            )
            .withColumn(
                "budget_utilization_pct",
                F.when(
                    F.col("budget_eur") > F.lit(0.0),
                    F.round(
                        (F.col("labor_cost_eur") / F.col("budget_eur")) * F.lit(100.0),
                        2,
                    ),
                ).otherwise(F.lit(None).cast("double")),
            )
            .withColumn("_gold_updated_at", F.current_timestamp())
            .select(*GOLD_PROJECT_PROFITABILITY_COLUMNS)
        )

        write_delta_overwrite(combined_df, target_path)
    finally:
        ts_enriched_df.unpersist()

    persisted_df = spark.read.format("delta").load(target_path)

    dq_results = [
        check_expected_columns(
            persisted_df,
            GOLD_PROJECT_PROFITABILITY_COLUMNS,
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_project_profitability",
        ),
        check_non_empty_partition(
            persisted_df,
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_project_profitability",
        ),
        check_not_null(
            persisted_df,
            "project_id",
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_project_profitability",
        ),
        check_not_null(
            persisted_df,
            "year_month",
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_project_profitability",
        ),
        check_unique_key(
            persisted_df,
            ["project_id", "year_month"],
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_project_profitability",
        ),
        check_zero_null_eur(
            persisted_df,
            "net_revenue_eur",
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_project_profitability",
        ),
        check_zero_null_eur(
            persisted_df,
            "labor_cost_eur",
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_project_profitability",
        ),
        build_dq_result(
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_project_profitability",
            check_name="scd2_point_in_time_match",
            severity="ERROR",
            passed=unmatched_scd2_rows == 0,
            failed_count=unmatched_scd2_rows,
            total_count=total_ts_rows,
        ),
    ]
    write_audit_results(spark, dq_results, audit_path)
    enforce_dq_gate(dq_results)
    return persisted_df


def run(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
) -> DataFrame:
    """Build `gold/gold_project_profitability` and print summary counts."""
    gold_df = build_project_profitability(
        spark,
        batch_date=batch_date,
        lakehouse_root=lakehouse_root,
        run_id=run_id,
    )
    print(
        f"Gold project profitability complete for batch_date={batch_date}: rows={gold_df.count()}"
    )
    return gold_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build gold_project_profitability.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("gold-project-profitability")
    try:
        run(spark, args.batch_date, args.lakehouse_root, args.run_id)
    finally:
        spark.stop()
