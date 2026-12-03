"""Gold point-in-time ML feature table builder for `gold_employee_churn_features`.

Grain / Primary Key: `emp_id` (one row per active employee at the leak-free snapshot cut).

Strict anti-leakage design (per `docs/architecture.md` Section 3.3,
`docs/STUDENT_ASSIGNMENT.md` Section 4.2.C, and `docs/SANITY_CHECKS.md` §2.4):
- Default feature cutoff is **Day 17 (`2026-01-17`)**, immediately after Wave 1 closes
  (`2026-01-09`..`2026-01-16`). When invoked on an earlier `batch_date` (e.g., 14-day
  dev slice `2026-01-14`), `effective_cutoff = min(batch_date, cutoff_date)`.
- ALL features (`department`, `seniority_level`, `compa_ratio`, `tenure_years`,
  `months_since_promotion`, `work_mode`, `distance_km`, `manager_id`, `avg_daily_hours`,
  `weekend_work_days`, Wave 1 `enps_score`, `q02_score`..`q10_score`) are computed strictly
  from data observed on or before `effective_cutoff`. Post-cutoff HR changes, timesheets,
  and Wave 2 surveys are NEVER read into feature columns.
- ONLY the supervised label `churned_within_quarter` (`0`/`1`) inspects subsequent
  terminations in `(effective_cutoff, min(batch_date, effective_cutoff + horizon_days)]`
  (default `horizon_days = 90` days = 1 quarter).
"""

from __future__ import annotations

import argparse
import uuid
from datetime import timedelta

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from dq.checks import check_non_empty_partition, check_unique_key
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

DEFAULT_CUTOFF_DATE = "2026-01-17"
DEFAULT_HORIZON_DAYS = 90

Q_SCORE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("Q02", "q02_score"),
    ("Q03", "q03_score"),
    ("Q04", "q04_score"),
    ("Q05", "q05_score"),
    ("Q06", "q06_score"),
    ("Q07", "q07_score"),
    ("Q08", "q08_score"),
    ("Q09", "q09_score"),
    ("Q10", "q10_score"),
)

GOLD_EMPLOYEE_CHURN_FEATURES_COLUMNS = [
    "emp_id",
    "department",
    "seniority_level",
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "work_mode",
    "distance_km",
    "manager_id",
    "avg_daily_hours",
    "weekend_work_days",
    "enps_score",
    *[col_name for _, col_name in Q_SCORE_COLUMNS],
    "churned_within_quarter",
    "_gold_updated_at",
]


def build_employee_churn_features(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
    *,
    cutoff_date: str = DEFAULT_CUTOFF_DATE,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
) -> DataFrame:
    """Build leak-free `gold/gold_employee_churn_features` up to `batch_date`."""
    parsed_batch = parse_batch_date(batch_date)
    parsed_cutoff = parse_batch_date(cutoff_date)
    effective_cutoff = min(parsed_batch, parsed_cutoff)
    horizon_end = min(parsed_batch, effective_cutoff + timedelta(days=horizon_days))

    iso_date = parsed_batch.isoformat()
    cutoff_lit = F.to_date(F.lit(effective_cutoff.isoformat()))
    batch_lit = F.to_date(F.lit(iso_date))
    horizon_lit = F.to_date(F.lit(horizon_end.isoformat()))

    resolved_lakehouse = get_lakehouse_root(lakehouse_root)
    resolved_run_id = run_id or f"gold-churn-features-{iso_date}-{uuid.uuid4().hex[:8]}"

    employees_path = join_path(resolved_lakehouse, "silver", "silver_employees_scd2")
    timesheets_path = join_path(resolved_lakehouse, "silver", "silver_timesheets")
    responses_path = join_path(resolved_lakehouse, "silver", "silver_survey_responses")
    answers_path = join_path(resolved_lakehouse, "silver", "silver_survey_answers")
    target_path = join_path(resolved_lakehouse, "gold", "gold_employee_churn_features")
    audit_path = join_path(resolved_lakehouse, "dq", "dq_audit_results")

    employees_all_df = spark.read.format("delta").load(employees_path)

    # 1. Point-in-time HR snapshot strictly at `effective_cutoff` (active employees only).
    hr_cutoff_df = employees_all_df.filter(
        (F.col("valid_from") <= cutoff_lit)
        & (F.col("valid_to") > cutoff_lit)
        & (F.col("is_active") == F.lit(True))
    ).select(
        "emp_id",
        "department",
        "seniority_level",
        "hourly_rate_eur",
        "hire_date",
        "last_promotion_date",
        "work_mode",
        "distance_km",
        "manager_id",
    )

    # Peer median hourly rate per `(department, seniority_level)` at `effective_cutoff`.
    peer_median_df = hr_cutoff_df.groupBy("department", "seniority_level").agg(
        F.median("hourly_rate_eur").cast("double").alias("_peer_median_rate")
    )

    hr_features_df = (
        hr_cutoff_df.join(peer_median_df, on=["department", "seniority_level"], how="left")
        .withColumn(
            "compa_ratio",
            F.when(
                F.col("_peer_median_rate") > F.lit(0.0),
                F.round(F.col("hourly_rate_eur") / F.col("_peer_median_rate"), 4),
            )
            .otherwise(F.lit(None).cast("double"))
            .cast("double"),
        )
        .withColumn(
            "tenure_years",
            F.round(F.datediff(cutoff_lit, F.col("hire_date")) / F.lit(365.25), 4).cast("double"),
        )
        .withColumn(
            "months_since_promotion",
            F.round(
                F.months_between(
                    cutoff_lit, F.coalesce(F.col("last_promotion_date"), F.col("hire_date"))
                ),
                2,
            ).cast("double"),
        )
        .select(
            "emp_id",
            "department",
            "seniority_level",
            "compa_ratio",
            "tenure_years",
            "months_since_promotion",
            "work_mode",
            "distance_km",
            "manager_id",
        )
    )

    # 2. Early timesheet behavior strictly `work_date <= cutoff` and `_batch_date <= cutoff`.
    daily_ts_df = (
        spark.read.format("delta")
        .load(timesheets_path)
        .filter((F.col("_batch_date") <= cutoff_lit) & (F.col("work_date") <= cutoff_lit))
        .groupBy("emp_id", "work_date")
        .agg(F.sum("hours").cast("double").alias("_daily_hours"))
    )
    ts_features_df = daily_ts_df.groupBy("emp_id").agg(
        F.round(F.avg("_daily_hours"), 2).cast("double").alias("avg_daily_hours"),
        F.sum(F.when(F.dayofweek(F.col("work_date")).isin(1, 7), F.lit(1)).otherwise(F.lit(0)))
        .cast("long")
        .alias("weekend_work_days"),
    )

    # 3. Wave 1 survey features strictly observed on or before `effective_cutoff`.
    w1_resp_window = Window.partitionBy("emp_id").orderBy(
        F.col("submitted_at").desc(),
        F.col("survey_id").desc(),
    )
    w1_resp_df = (
        spark.read.format("delta")
        .load(responses_path)
        .filter(
            (F.col("survey_wave") == F.lit(1))
            & (F.col("_batch_date") <= cutoff_lit)
            & (F.to_date(F.col("submitted_at")) <= cutoff_lit)
        )
        .withColumn("_rn", F.row_number().over(w1_resp_window))
        .filter(F.col("_rn") == 1)
        .select("emp_id", "survey_id", F.col("enps_score").cast("int").alias("enps_score"))
    )

    w1_answers_df = (
        spark.read.format("delta")
        .load(answers_path)
        .filter((F.col("survey_wave") == F.lit(1)) & (F.col("_batch_date") <= cutoff_lit))
        .select("survey_id", "question_id", "numeric_score")
    )
    q_exprs = [
        F.max(F.when(F.col("question_id") == F.lit(q_id), F.col("numeric_score")))
        .cast("int")
        .alias(col_name)
        for q_id, col_name in Q_SCORE_COLUMNS
    ]
    w1_scores_df = (
        w1_resp_df.join(w1_answers_df, on="survey_id", how="left")
        .groupBy("emp_id", "enps_score")
        .agg(*q_exprs)
    )

    # 4. Future churn target strictly in `(effective_cutoff, min(batch_date, cutoff + horizon)]`.
    churn_target_df = (
        employees_all_df.filter(
            (F.col("valid_from") <= batch_lit)
            & (F.col("is_active") == F.lit(False))
            & F.col("termination_date").isNotNull()
            & (F.col("termination_date") > cutoff_lit)
            & (F.col("termination_date") <= horizon_lit)
        )
        .select("emp_id")
        .distinct()
        .withColumn("churned_within_quarter", F.lit(1).cast("int"))
    )

    gold_df = (
        hr_features_df.join(ts_features_df, on="emp_id", how="left")
        .join(w1_scores_df, on="emp_id", how="left")
        .join(churn_target_df, on="emp_id", how="left")
        .withColumn(
            "avg_daily_hours",
            F.coalesce(F.col("avg_daily_hours"), F.lit(0.0)).cast("double"),
        )
        .withColumn(
            "weekend_work_days",
            F.coalesce(F.col("weekend_work_days"), F.lit(0)).cast("long"),
        )
        .withColumn(
            "churned_within_quarter",
            F.coalesce(F.col("churned_within_quarter"), F.lit(0)).cast("int"),
        )
        .withColumn("_gold_updated_at", F.current_timestamp())
        .select(*GOLD_EMPLOYEE_CHURN_FEATURES_COLUMNS)
    )

    write_delta_overwrite(gold_df, target_path)
    persisted_df = spark.read.format("delta").load(target_path)

    total_rows = persisted_df.count()
    invalid_target_rows = persisted_df.filter(
        ~F.col("churned_within_quarter").isin(0, 1) | F.col("churned_within_quarter").isNull()
    ).count()

    dq_results = [
        check_expected_columns(
            persisted_df,
            GOLD_EMPLOYEE_CHURN_FEATURES_COLUMNS,
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_employee_churn_features",
        ),
        check_non_empty_partition(
            persisted_df,
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_employee_churn_features",
        ),
        check_not_null(
            persisted_df,
            "emp_id",
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_employee_churn_features",
        ),
        check_not_null(
            persisted_df,
            "compa_ratio",
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_employee_churn_features",
        ),
        check_unique_key(
            persisted_df,
            ["emp_id"],
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_employee_churn_features",
        ),
        build_dq_result(
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_employee_churn_features",
            check_name="valid_binary_churn_target",
            severity="ERROR",
            passed=invalid_target_rows == 0,
            failed_count=invalid_target_rows,
            total_count=total_rows,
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
    *,
    cutoff_date: str = DEFAULT_CUTOFF_DATE,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
) -> DataFrame:
    """Build `gold/gold_employee_churn_features` and print summary counts."""
    gold_df = build_employee_churn_features(
        spark,
        batch_date=batch_date,
        lakehouse_root=lakehouse_root,
        run_id=run_id,
        cutoff_date=cutoff_date,
        horizon_days=horizon_days,
    )
    churners = gold_df.filter(F.col("churned_within_quarter") == 1).count()
    print(
        f"Gold employee churn features complete for batch_date={batch_date} "
        f"(cutoff={cutoff_date}): rows={gold_df.count()}, churned_within_quarter={churners}"
    )
    return gold_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build gold_employee_churn_features.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    parser.add_argument(
        "--cutoff-date",
        default=DEFAULT_CUTOFF_DATE,
        help="Leak-free snapshot cutoff date (default: 2026-01-17 / Day 17).",
    )
    parser.add_argument(
        "--horizon-days",
        type=int,
        default=DEFAULT_HORIZON_DAYS,
        help="Target churn prediction horizon in days after cutoff (default: 90).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("gold-employee-churn-features")
    try:
        run(
            spark,
            args.batch_date,
            args.lakehouse_root,
            args.run_id,
            cutoff_date=args.cutoff_date,
            horizon_days=args.horizon_days,
        )
    finally:
        spark.stop()
