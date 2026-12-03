"""Unit tests for Bonus Phase 8 Spark MLlib churn prediction pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from spark_jobs.common.io import write_delta_overwrite
from spark_jobs.common.spark_session import join_path
from spark_jobs.gold.train_churn_model import PREDICTIONS_COLUMNS, train_churn_model

CHURN_FEATURES_SCHEMA = StructType(
    [
        StructField("emp_id", StringType(), False),
        StructField("department", StringType(), True),
        StructField("seniority_level", StringType(), True),
        StructField("compa_ratio", DoubleType(), True),
        StructField("tenure_years", DoubleType(), True),
        StructField("months_since_promotion", DoubleType(), True),
        StructField("work_mode", StringType(), True),
        StructField("distance_km", DoubleType(), True),
        StructField("manager_id", StringType(), True),
        StructField("avg_daily_hours", DoubleType(), True),
        StructField("weekend_work_days", LongType(), True),
        StructField("enps_score", IntegerType(), True),
        StructField("q02_score", IntegerType(), True),
        StructField("q03_score", IntegerType(), True),
        StructField("q04_score", IntegerType(), True),
        StructField("q05_score", IntegerType(), True),
        StructField("q06_score", IntegerType(), True),
        StructField("q07_score", IntegerType(), True),
        StructField("q08_score", IntegerType(), True),
        StructField("q09_score", IntegerType(), True),
        StructField("q10_score", IntegerType(), True),
        StructField("churned_within_quarter", IntegerType(), False),
        StructField("_gold_updated_at", TimestampType(), True),
    ]
)


def test_train_churn_model_outputs_roc_auc_importances_and_predictions(
    spark, tmp_path: Path
) -> None:
    """Verify Spark MLlib training learns synthetic churn signal and persists all 3 Gold tables."""
    lh = str(tmp_path / "lakehouse")
    now = datetime.now(timezone.utc)

    rows = []
    for i in range(80):
        churned = 1 if i < 20 else 0
        dept = "Engineering" if i % 2 == 0 else "Sales"
        sen = "Senior" if i % 3 == 0 else "Mid"
        mode = "Onsite" if churned else "Remote"
        compa = 0.72 + (i % 5) * 0.02 if churned else 1.05 + (i % 5) * 0.03
        enps = (2 + (i % 3)) if churned else (8 + (i % 3))
        if i % 10 == 9:
            enps = None  # Verify median imputation handles missing Wave 1 survey scores
        q_val = 2 if churned else 4
        rows.append(
            (
                f"EMP_{i:04d}",
                dept,
                sen,
                compa,
                1.5 + (i % 6) * 0.5,
                24.0 if churned else 6.0,
                mode,
                45.0 if churned else 5.0,
                "MGR_1",
                9.5 if churned else 7.5,
                3 if churned else 0,
                enps,
                q_val if enps is not None else None,
                1 if (churned and enps is not None) else (5 if enps is not None else None),
                q_val if enps is not None else None,
                q_val if enps is not None else None,
                q_val if enps is not None else None,
                q_val if enps is not None else None,
                q_val if enps is not None else None,
                q_val if enps is not None else None,
                q_val if enps is not None else None,
                churned,
                now,
            )
        )

    feat_df = spark.createDataFrame(rows, schema=CHURN_FEATURES_SCHEMA)
    write_delta_overwrite(feat_df, join_path(lh, "gold", "gold_employee_churn_features"))

    metrics_df, importance_df, predictions_df = train_churn_model(
        spark,
        batch_date="2026-07-19",
        lakehouse_root=lh,
        run_id="test-churn-ml",
        seed=42,
    )

    assert metrics_df.count() == 6  # 3 models x (train, validation)
    selected_val = [
        r for r in metrics_df.collect() if r["is_selected"] and r["split"] == "validation"
    ]
    assert len(selected_val) == 1
    assert selected_val[0]["roc_auc"] >= 0.85

    importances = importance_df.orderBy("rank").collect()
    assert len(importances) >= 10
    assert abs(sum(r["importance"] for r in importances) - 1.0) < 0.05

    assert predictions_df.columns == PREDICTIONS_COLUMNS
    assert predictions_df.count() == 80
    probs = [r["churn_probability"] for r in predictions_df.collect()]
    assert all(0.0 <= p <= 1.0 for p in probs)
    tiers = {r["risk_tier"] for r in predictions_df.collect()}
    assert tiers.issubset({"High", "Medium", "Low"})
