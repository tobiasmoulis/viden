"""Gold data mart builder for `gold_hr_enps_analytics` (and `gold_hr_survey_comments`).

Grain / Primary Key:
- `gold_hr_enps_analytics`: `(department, seniority_level, work_mode, survey_wave)`
- `gold_hr_survey_comments`: anonymized curated Gold comments table (no PII `full_name`)
  powering filterable written employee feedback in the HR Reporting tab without reading Silver.

Metrics (per `docs/architecture.md` Section 3.3 & `docs/SANITY_CHECKS.md` §2.1):
- `respondent_count`: total valid survey respondents in the cohort and wave
- `enps_score`: `((Promoters / Total) - (Detractors / Total)) * 100` in `[-100, +100]`
- `avg_work_life_balance` (`Q02`) .. `avg_recognition` (`Q10`): mean numeric driver scores (1-5)
- `voluntary_attrition_rate` & `involuntary_attrition_rate`: cohort departure proportions
  in `[0.0, 1.0]` computed from `silver_employees_scd2` up to `batch_date`
"""

from __future__ import annotations

import argparse
import uuid

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DateType,
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from dq.checks import check_non_empty_partition, check_unique_key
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

DRIVER_QUESTIONS: tuple[tuple[str, str], ...] = (
    ("Q02", "avg_work_life_balance"),
    ("Q03", "avg_compensation_fairness"),
    ("Q04", "avg_manager_support"),
    ("Q05", "avg_career_growth"),
    ("Q06", "avg_role_clarity"),
    ("Q07", "avg_team_collaboration"),
    ("Q08", "avg_tools_and_processes"),
    ("Q09", "avg_leadership_vision"),
    ("Q10", "avg_recognition"),
)

GOLD_HR_ENPS_ANALYTICS_COLUMNS = [
    "department",
    "seniority_level",
    "work_mode",
    "survey_wave",
    "respondent_count",
    "enps_score",
    *[col_name for _, col_name in DRIVER_QUESTIONS],
    "voluntary_attrition_rate",
    "involuntary_attrition_rate",
    "_gold_updated_at",
]

GOLD_HR_ENPS_ANALYTICS_SCHEMA = StructType(
    [
        StructField("department", StringType(), True),
        StructField("seniority_level", StringType(), True),
        StructField("work_mode", StringType(), True),
        StructField("survey_wave", IntegerType(), True),
        StructField("respondent_count", LongType(), True),
        StructField("enps_score", DoubleType(), True),
        *[StructField(col_name, DoubleType(), True) for _, col_name in DRIVER_QUESTIONS],
        StructField("voluntary_attrition_rate", DoubleType(), True),
        StructField("involuntary_attrition_rate", DoubleType(), True),
        StructField("_gold_updated_at", TimestampType(), True),
    ]
)

GOLD_HR_SURVEY_COMMENTS_COLUMNS = [
    "survey_wave",
    "submitted_date",
    "department",
    "seniority_level",
    "work_mode",
    "enps_category",
    "question_id",
    "dimension",
    "numeric_score",
    "written_answer",
    "_gold_updated_at",
]

GOLD_HR_SURVEY_COMMENTS_SCHEMA = StructType(
    [
        StructField("survey_wave", IntegerType(), True),
        StructField("submitted_date", DateType(), True),
        StructField("department", StringType(), True),
        StructField("seniority_level", StringType(), True),
        StructField("work_mode", StringType(), True),
        StructField("enps_category", StringType(), True),
        StructField("question_id", StringType(), True),
        StructField("dimension", StringType(), True),
        StructField("numeric_score", IntegerType(), True),
        StructField("written_answer", StringType(), True),
        StructField("_gold_updated_at", TimestampType(), True),
    ]
)


def build_hr_enps_analytics(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
) -> DataFrame:
    """Build `gold/gold_hr_enps_analytics` and `gold/gold_hr_survey_comments` up to `batch_date`."""
    iso_date = parse_batch_date(batch_date).isoformat()
    batch_lit = F.to_date(F.lit(iso_date))
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)
    resolved_run_id = run_id or f"gold-hr-enps-{iso_date}-{uuid.uuid4().hex[:8]}"

    responses_path = join_path(resolved_lakehouse, "silver", "silver_survey_responses")
    answers_path = join_path(resolved_lakehouse, "silver", "silver_survey_answers")
    employees_path = join_path(resolved_lakehouse, "silver", "silver_employees_scd2")
    target_path = join_path(resolved_lakehouse, "gold", "gold_hr_enps_analytics")
    comments_path = join_path(resolved_lakehouse, "gold", "gold_hr_survey_comments")
    audit_path = join_path(resolved_lakehouse, "dq", "dq_audit_results")

    responses_df = (
        spark.read.format("delta")
        .load(responses_path)
        .filter(F.col("_batch_date") <= batch_lit)
        .select("survey_id", "emp_id", "survey_wave", "submitted_at", "enps_category")
    )

    input_response_count = responses_df.count()
    if input_response_count == 0:
        empty_df = spark.createDataFrame([], schema=GOLD_HR_ENPS_ANALYTICS_SCHEMA)
        empty_comments_df = spark.createDataFrame([], schema=GOLD_HR_SURVEY_COMMENTS_SCHEMA)
        write_delta_overwrite(empty_df, target_path)
        write_delta_overwrite(empty_comments_df, comments_path)
        persisted_df = spark.read.format("delta").load(target_path)
        dq_results = [
            check_expected_columns(
                persisted_df,
                GOLD_HR_ENPS_ANALYTICS_COLUMNS,
                run_id=resolved_run_id,
                batch_date=iso_date,
                layer="gold",
                table_name="gold_hr_enps_analytics",
            ),
            check_non_empty_partition(
                persisted_df,
                run_id=resolved_run_id,
                batch_date=iso_date,
                layer="gold",
                table_name="gold_hr_enps_analytics",
                severity="WARN",
            ),
        ]
        write_audit_results(spark, dq_results, audit_path)
        enforce_dq_gate(dq_results)
        return persisted_df

    employees_df = (
        spark.read.format("delta")
        .load(employees_path)
        .select(
            "emp_id",
            "department",
            "seniority_level",
            "work_mode",
            "is_active",
            "termination_date",
            "churn_type",
            "valid_from",
            "valid_to",
        )
    )

    # 1. Attribute each survey submission to the employee's point-in-time cohort on submitted_at.
    emp_pit = employees_df.select(
        F.col("emp_id").alias("_emp_id"),
        "department",
        "seniority_level",
        "work_mode",
        "valid_from",
        "valid_to",
    )
    resp_with_date = responses_df.withColumn("submitted_date", F.to_date(F.col("submitted_at")))
    resp_enriched_df = (
        resp_with_date.join(
            emp_pit,
            (resp_with_date["emp_id"] == emp_pit["_emp_id"])
            & (resp_with_date["submitted_date"] >= emp_pit["valid_from"])
            & (resp_with_date["submitted_date"] < emp_pit["valid_to"]),
            how="inner",
        )
        .select(
            "survey_id",
            "submitted_date",
            "department",
            "seniority_level",
            "work_mode",
            "survey_wave",
            "enps_category",
        )
        .persist()
    )

    try:
        # 2. Compute respondent_count and canonical eNPS = (% Promoters - % Detractors) * 100.
        enps_agg_df = (
            resp_enriched_df.groupBy("department", "seniority_level", "work_mode", "survey_wave")
            .agg(
                F.count("survey_id").cast("long").alias("respondent_count"),
                F.sum(
                    F.when(F.col("enps_category") == F.lit("Promoter"), F.lit(1)).otherwise(
                        F.lit(0)
                    )
                ).alias("_promoters"),
                F.sum(
                    F.when(F.col("enps_category") == F.lit("Detractor"), F.lit(1)).otherwise(
                        F.lit(0)
                    )
                ).alias("_detractors"),
            )
            .withColumn(
                "enps_score",
                F.round(
                    (
                        (F.col("_promoters").cast("double") / F.col("respondent_count"))
                        - (F.col("_detractors").cast("double") / F.col("respondent_count"))
                    )
                    * F.lit(100.0),
                    2,
                ).cast("double"),
            )
            .drop("_promoters", "_detractors")
        )

        # 3. Compute Q02-Q10 driver means & anonymized Gold written-comment view.
        answers_df = (
            spark.read.format("delta")
            .load(answers_path)
            .filter(F.col("_batch_date") <= batch_lit)
            .select(
                "survey_id",
                "question_id",
                "dimension",
                "numeric_score",
                "written_answer",
                "has_written_comment",
            )
        )
        answers_with_cohort_df = answers_df.join(resp_enriched_df, on="survey_id", how="inner")

        driver_exprs = [
            F.round(
                F.avg(
                    F.when(
                        F.col("question_id") == F.lit(q_id),
                        F.col("numeric_score").cast("double"),
                    )
                ),
                2,
            )
            .cast("double")
            .alias(col_name)
            for q_id, col_name in DRIVER_QUESTIONS
        ]
        drivers_agg_df = answers_with_cohort_df.groupBy(
            "department", "seniority_level", "work_mode", "survey_wave"
        ).agg(*driver_exprs)

        gold_comments_df = (
            answers_with_cohort_df.filter(
                (F.col("has_written_comment") == F.lit(True)) & F.col("written_answer").isNotNull()
            )
            .withColumn("_gold_updated_at", F.current_timestamp())
            .select(*GOLD_HR_SURVEY_COMMENTS_COLUMNS)
        )

        # 4. Compute voluntary and involuntary attrition rates per cohort up to batch_date.
        latest_emp_window = Window.partitionBy("emp_id").orderBy(F.col("valid_from").desc())
        emp_as_of_df = (
            employees_df.filter(F.col("valid_from") <= batch_lit)
            .withColumn("_rn", F.row_number().over(latest_emp_window))
            .filter(F.col("_rn") == 1)
            .drop("_rn")
        )
        is_churned = (~F.col("is_active")) & (
            F.col("termination_date").isNotNull() & (F.col("termination_date") <= batch_lit)
        )
        attrition_df = (
            emp_as_of_df.groupBy("department", "seniority_level", "work_mode")
            .agg(
                F.count("emp_id").cast("double").alias("_cohort_total"),
                F.sum(
                    F.when(
                        is_churned & (F.lower(F.col("churn_type")) == F.lit("voluntary")),
                        F.lit(1),
                    ).otherwise(F.lit(0))
                )
                .cast("double")
                .alias("_vol_count"),
                F.sum(
                    F.when(
                        is_churned & (F.lower(F.col("churn_type")) == F.lit("involuntary")),
                        F.lit(1),
                    ).otherwise(F.lit(0))
                )
                .cast("double")
                .alias("_invol_count"),
            )
            .withColumn(
                "voluntary_attrition_rate",
                F.round(F.col("_vol_count") / F.col("_cohort_total"), 4).cast("double"),
            )
            .withColumn(
                "involuntary_attrition_rate",
                F.round(F.col("_invol_count") / F.col("_cohort_total"), 4).cast("double"),
            )
            .select(
                "department",
                "seniority_level",
                "work_mode",
                "voluntary_attrition_rate",
                "involuntary_attrition_rate",
            )
        )

        gold_df = (
            enps_agg_df.join(
                drivers_agg_df,
                on=["department", "seniority_level", "work_mode", "survey_wave"],
                how="left",
            )
            .join(attrition_df, on=["department", "seniority_level", "work_mode"], how="left")
            .withColumn(
                "voluntary_attrition_rate",
                F.coalesce(F.col("voluntary_attrition_rate"), F.lit(0.0)).cast("double"),
            )
            .withColumn(
                "involuntary_attrition_rate",
                F.coalesce(F.col("involuntary_attrition_rate"), F.lit(0.0)).cast("double"),
            )
            .withColumn("_gold_updated_at", F.current_timestamp())
            .select(*GOLD_HR_ENPS_ANALYTICS_COLUMNS)
        )

        write_delta_overwrite(gold_df, target_path)
        write_delta_overwrite(gold_comments_df, comments_path)
    finally:
        resp_enriched_df.unpersist()

    persisted_df = spark.read.format("delta").load(target_path)

    dq_results = [
        check_expected_columns(
            persisted_df,
            GOLD_HR_ENPS_ANALYTICS_COLUMNS,
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_hr_enps_analytics",
        ),
        check_non_empty_partition(
            persisted_df,
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_hr_enps_analytics",
        ),
        check_not_null(
            persisted_df,
            "department",
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_hr_enps_analytics",
        ),
        check_not_null(
            persisted_df,
            "seniority_level",
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_hr_enps_analytics",
        ),
        check_not_null(
            persisted_df,
            "work_mode",
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_hr_enps_analytics",
        ),
        check_not_null(
            persisted_df,
            "survey_wave",
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_hr_enps_analytics",
        ),
        check_unique_key(
            persisted_df,
            ["department", "seniority_level", "work_mode", "survey_wave"],
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_hr_enps_analytics",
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
    """Build `gold/gold_hr_enps_analytics` (and comments table) and print summary counts."""
    gold_df = build_hr_enps_analytics(
        spark,
        batch_date=batch_date,
        lakehouse_root=lakehouse_root,
        run_id=run_id,
    )
    print(f"Gold HR eNPS analytics complete for batch_date={batch_date}: rows={gold_df.count()}")
    return gold_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build gold_hr_enps_analytics.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("gold-hr-enps-analytics")
    try:
        run(spark, args.batch_date, args.lakehouse_root, args.run_id)
    finally:
        spark.stop()
