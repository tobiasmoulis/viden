"""Gold data mart builder for `gold_department_finance`.

Grain / Primary Key: `(department, category, year_month)`.

Metrics (per `docs/architecture.md` Section 3.3 & `docs/STUDENT_ASSIGNMENT.md` Section 4.2.C):
- `total_expense_eur`: sum of EUR-normalized departmental expenses per `(department, category, ym)`
- `expense_count`: number of expense records in `(department, category, year_month)`
- `headcount`: active departmental headcount as of the effective end of `year_month`
  (`min(last_day(month), batch_date)`) from `silver_employees_scd2`
- `billable_utilization_pct`: departmental billable hours (attributed via point-in-time SCD2 join
  on `work_date`) divided by `headcount * working_days_in_month * 8.0 * 100`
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

GOLD_DEPARTMENT_FINANCE_COLUMNS = [
    "department",
    "category",
    "year_month",
    "total_expense_eur",
    "expense_count",
    "headcount",
    "billable_utilization_pct",
    "_gold_updated_at",
]


def build_department_finance(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
) -> DataFrame:
    """Build `gold/gold_department_finance` idempotently up to `batch_date`."""
    iso_date = parse_batch_date(batch_date).isoformat()
    batch_lit = F.to_date(F.lit(iso_date))
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)
    resolved_run_id = run_id or f"gold-dept-finance-{iso_date}-{uuid.uuid4().hex[:8]}"

    expenses_path = join_path(resolved_lakehouse, "silver", "silver_expenses")
    timesheets_path = join_path(resolved_lakehouse, "silver", "silver_timesheets")
    employees_path = join_path(resolved_lakehouse, "silver", "silver_employees_scd2")
    target_path = join_path(resolved_lakehouse, "gold", "gold_department_finance")
    audit_path = join_path(resolved_lakehouse, "dq", "dq_audit_results")

    expenses_df = (
        spark.read.format("delta")
        .load(expenses_path)
        .filter(F.col("_batch_date") <= batch_lit)
        .withColumn("year_month", F.date_format(F.col("expense_date"), "yyyy-MM"))
    )

    exp_agg_df = expenses_df.groupBy("department", "category", "year_month").agg(
        F.round(F.sum("amount_eur"), 2).cast("double").alias("total_expense_eur"),
        F.count("exp_id").cast("long").alias("expense_count"),
    )

    # Calendar metadata for each observed year_month (capped at batch_date for partial months).
    months_df = (
        exp_agg_df.select("year_month")
        .distinct()
        .withColumn("_month_start", F.to_date(F.concat(F.col("year_month"), F.lit("-01"))))
        .withColumn("_month_end", F.least(F.last_day(F.col("_month_start")), batch_lit))
        .withColumn(
            "_working_days",
            F.size(
                F.filter(
                    F.sequence(F.col("_month_start"), F.col("_month_end")),
                    lambda d: ~F.dayofweek(d).isin(1, 7),
                )
            ),
        )
    )

    employees_df = (
        spark.read.format("delta")
        .load(employees_path)
        .select(
            "emp_id",
            "department",
            "is_active",
            "valid_from",
            "valid_to",
        )
    )

    # Active departmental headcount as of each month's effective end date (no double counting).
    headcount_df = (
        months_df.join(
            employees_df.filter(F.col("is_active") == F.lit(True)),
            (F.col("valid_from") <= F.col("_month_end"))
            & (F.col("valid_to") > F.col("_month_end")),
            how="left",
        )
        .groupBy("department", "year_month", "_working_days")
        .agg(F.countDistinct("emp_id").cast("long").alias("headcount"))
    )

    # Point-in-time billable hours attributed to the employee's department on `work_date`.
    timesheets_df = (
        spark.read.format("delta")
        .load(timesheets_path)
        .filter(F.col("_batch_date") <= batch_lit)
        .select("emp_id", "work_date", "hours")
    )
    emp_pit = employees_df.select(
        F.col("emp_id").alias("_emp_id"),
        F.col("department").alias("department"),
        F.col("valid_from"),
        F.col("valid_to"),
    )
    dept_hours_df = (
        timesheets_df.join(
            emp_pit,
            (timesheets_df["emp_id"] == emp_pit["_emp_id"])
            & (timesheets_df["work_date"] >= emp_pit["valid_from"])
            & (timesheets_df["work_date"] < emp_pit["valid_to"]),
            how="inner",
        )
        .withColumn("year_month", F.date_format(F.col("work_date"), "yyyy-MM"))
        .groupBy("department", "year_month")
        .agg(F.sum("hours").cast("double").alias("_dept_billable_hours"))
    )

    dept_metrics_df = (
        headcount_df.join(dept_hours_df, on=["department", "year_month"], how="left")
        .withColumn(
            "_capacity_hours",
            F.col("headcount").cast("double") * F.col("_working_days").cast("double") * F.lit(8.0),
        )
        .withColumn(
            "billable_utilization_pct",
            F.when(
                F.col("_capacity_hours") > F.lit(0.0),
                F.round(
                    (
                        F.coalesce(F.col("_dept_billable_hours"), F.lit(0.0))
                        / F.col("_capacity_hours")
                    )
                    * F.lit(100.0),
                    2,
                ),
            ).otherwise(F.lit(None).cast("double")),
        )
        .select("department", "year_month", "headcount", "billable_utilization_pct")
    )

    gold_df = (
        exp_agg_df.join(dept_metrics_df, on=["department", "year_month"], how="left")
        .withColumn("headcount", F.coalesce(F.col("headcount"), F.lit(0)).cast("long"))
        .withColumn("_gold_updated_at", F.current_timestamp())
        .select(*GOLD_DEPARTMENT_FINANCE_COLUMNS)
    )

    write_delta_overwrite(gold_df, target_path)
    persisted_df = spark.read.format("delta").load(target_path)

    dq_results = [
        check_expected_columns(
            persisted_df,
            GOLD_DEPARTMENT_FINANCE_COLUMNS,
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_department_finance",
        ),
        check_non_empty_partition(
            persisted_df,
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_department_finance",
        ),
        check_not_null(
            persisted_df,
            "department",
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_department_finance",
        ),
        check_not_null(
            persisted_df,
            "category",
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_department_finance",
        ),
        check_not_null(
            persisted_df,
            "year_month",
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_department_finance",
        ),
        check_unique_key(
            persisted_df,
            ["department", "category", "year_month"],
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_department_finance",
        ),
        check_zero_null_eur(
            persisted_df,
            "total_expense_eur",
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_department_finance",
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
    """Build `gold/gold_department_finance` and print summary counts."""
    gold_df = build_department_finance(
        spark,
        batch_date=batch_date,
        lakehouse_root=lakehouse_root,
        run_id=run_id,
    )
    print(f"Gold department finance complete for batch_date={batch_date}: rows={gold_df.count()}")
    return gold_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build gold_department_finance.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("gold-department-finance")
    try:
        run(spark, args.batch_date, args.lakehouse_root, args.run_id)
    finally:
        spark.stop()
