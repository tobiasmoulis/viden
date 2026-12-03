"""Gold data mart builder for `gold_client_engagement`.

Grain / Primary Key: `(client_id, client_tier, event_type, event_date)`.

Metrics (per `docs/architecture.md` Section 3.3 & `docs/STUDENT_ASSIGNMENT.md` Section 4.2.C):
- `event_count`: total CRM events for the client/type/day
- `avg_api_latency_ms`: mean `latency_ms` for `api_call` events (`NULL` for other event types)
- `critical_ticket_count`: count of `support_ticket` events with `lower(severity) == 'critical'`
- `pipeline_arr_delta_eur`: sum of `arr_delta_eur` for `contract_renewal` events (`0.0` otherwise)
"""

from __future__ import annotations

import argparse
import uuid

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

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

GOLD_CLIENT_ENGAGEMENT_COLUMNS = [
    "client_id",
    "client_tier",
    "event_type",
    "event_date",
    "event_count",
    "avg_api_latency_ms",
    "critical_ticket_count",
    "pipeline_arr_delta_eur",
    "_gold_updated_at",
]


def build_client_engagement(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
) -> DataFrame:
    """Build `gold/gold_client_engagement` idempotently up to `batch_date`."""
    iso_date = parse_batch_date(batch_date).isoformat()
    batch_lit = F.to_date(F.lit(iso_date))
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)
    resolved_run_id = run_id or f"gold-client-engagement-{iso_date}-{uuid.uuid4().hex[:8]}"

    # Enable AQE to handle skewed VIP_CORP_001 aggregations cleanly.
    spark.conf.set("spark.sql.adaptive.enabled", "true")

    crm_path = join_path(resolved_lakehouse, "silver", "silver_crm_events")
    target_path = join_path(resolved_lakehouse, "gold", "gold_client_engagement")
    audit_path = join_path(resolved_lakehouse, "dq", "dq_audit_results")

    crm_df = spark.read.format("delta").load(crm_path).filter(F.col("_batch_date") <= batch_lit)

    gold_df = (
        crm_df.groupBy("client_id", "client_tier", "event_type", "event_date")
        .agg(
            F.count("event_id").cast("long").alias("event_count"),
            F.round(
                F.avg(
                    F.when(
                        F.col("event_type") == F.lit("api_call"),
                        F.col("latency_ms").cast("double"),
                    )
                ),
                2,
            )
            .cast("double")
            .alias("avg_api_latency_ms"),
            F.coalesce(
                F.sum(
                    F.when(
                        (F.col("event_type") == F.lit("support_ticket"))
                        & (F.lower(F.col("severity")) == F.lit("critical")),
                        F.lit(1),
                    ).otherwise(F.lit(0))
                ),
                F.lit(0),
            )
            .cast("long")
            .alias("critical_ticket_count"),
            F.round(
                F.coalesce(
                    F.sum(
                        F.when(
                            F.col("event_type") == F.lit("contract_renewal"),
                            F.col("arr_delta_eur").cast("double"),
                        )
                    ),
                    F.lit(0.0),
                ),
                2,
            )
            .cast("double")
            .alias("pipeline_arr_delta_eur"),
        )
        .withColumn("_gold_updated_at", F.current_timestamp())
        .select(*GOLD_CLIENT_ENGAGEMENT_COLUMNS)
    )

    write_delta_overwrite(gold_df, target_path)
    persisted_df = spark.read.format("delta").load(target_path)

    dq_results = [
        check_expected_columns(
            persisted_df,
            GOLD_CLIENT_ENGAGEMENT_COLUMNS,
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_client_engagement",
        ),
        check_non_empty_partition(
            persisted_df,
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_client_engagement",
        ),
        check_not_null(
            persisted_df,
            "client_id",
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_client_engagement",
        ),
        check_not_null(
            persisted_df,
            "client_tier",
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_client_engagement",
        ),
        check_not_null(
            persisted_df,
            "event_type",
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_client_engagement",
        ),
        check_not_null(
            persisted_df,
            "event_date",
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_client_engagement",
        ),
        check_unique_key(
            persisted_df,
            ["client_id", "client_tier", "event_type", "event_date"],
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_client_engagement",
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
    """Build `gold/gold_client_engagement` and print summary counts."""
    gold_df = build_client_engagement(
        spark,
        batch_date=batch_date,
        lakehouse_root=lakehouse_root,
        run_id=run_id,
    )
    print(f"Gold client engagement complete for batch_date={batch_date}: rows={gold_df.count()}")
    return gold_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build gold_client_engagement.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("gold-client-engagement")
    try:
        run(spark, args.batch_date, args.lakehouse_root, args.run_id)
    finally:
        spark.stop()
