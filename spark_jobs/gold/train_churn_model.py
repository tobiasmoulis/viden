"""Bonus Phase 8 — Spark MLlib Predictive Churn Pipeline over `gold_employee_churn_features`.

Trains and evaluates 3 leak-free PySpark MLlib binary classifiers on the Day 17
snapshot (`gold/gold_employee_churn_features`) to predict `churned_within_quarter`:
1. Regularized Logistic Regression (`LogisticRegression`, standardized features)
2. Random Forest (`RandomForestClassifier`, 100 trees, depth 5)
3. Gradient-Boosted Trees (`GBTClassifier`, 40 iterations, depth 4)

All preprocessing (`Imputer`, `StringIndexer`, `OneHotEncoder`, `StandardScaler`) and
class-imbalance weighting (`weightCol`) are fit strictly on the 80% stratified training
split so zero validation information leaks into model evaluation.

Persists 3 Gold Delta tables (consumed by Streamlit Tab 2 via DuckDB):
- `gold/gold_churn_model_metrics`
- `gold/gold_churn_feature_importance`
- `gold/gold_churn_predictions`
"""

from __future__ import annotations

import argparse
import uuid
from datetime import datetime, timezone

from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    GBTClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import (
    Imputer,
    OneHotEncoder,
    StandardScaler,
    StringIndexer,
    VectorAssembler,
)
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (
    BooleanType,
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

CATEGORICAL_FEATURES: tuple[str, ...] = ("department", "seniority_level", "work_mode")

NUMERIC_FEATURES: tuple[str, ...] = (
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "distance_km",
    "avg_daily_hours",
    "weekend_work_days",
    "responded_wave1",
    "enps_score",
    "q02_score",
    "q03_score",
    "q04_score",
    "q05_score",
    "q06_score",
    "q07_score",
    "q08_score",
    "q09_score",
    "q10_score",
)

HUMAN_FEATURE_LABELS: dict[str, str] = {
    "compa_ratio": "Compa-Ratio (Pay vs. Peer Median)",
    "tenure_years": "Tenure (Years)",
    "months_since_promotion": "Months Since Last Promotion",
    "distance_km": "Commute Distance (km)",
    "avg_daily_hours": "Early Avg Daily Hours",
    "weekend_work_days": "Early Weekend Work Days",
    "responded_wave1": "Responded to Wave 1 Survey",
    "enps_score": "Wave 1 eNPS Score (Q01)",
    "q02_score": "Q02 · Work-Life Balance",
    "q03_score": "Q03 · Compensation Fairness",
    "q04_score": "Q04 · Manager Support",
    "q05_score": "Q05 · Career Growth",
    "q06_score": "Q06 · Role Clarity",
    "q07_score": "Q07 · Team Collaboration",
    "q08_score": "Q08 · Tools & Processes",
    "q09_score": "Q09 · Leadership Vision",
    "q10_score": "Q10 · Recognition",
}

METRICS_SCHEMA = StructType(
    [
        StructField("model_name", StringType(), False),
        StructField("split", StringType(), False),
        StructField("roc_auc", DoubleType(), False),
        StructField("pr_auc", DoubleType(), False),
        StructField("train_rows", LongType(), False),
        StructField("val_rows", LongType(), False),
        StructField("positive_rate", DoubleType(), False),
        StructField("is_selected", BooleanType(), False),
        StructField("trained_at", TimestampType(), False),
    ]
)

IMPORTANCE_SCHEMA = StructType(
    [
        StructField("rank", IntegerType(), False),
        StructField("feature_name", StringType(), False),
        StructField("importance", DoubleType(), False),
        StructField("model_name", StringType(), False),
        StructField("trained_at", TimestampType(), False),
    ]
)

PREDICTIONS_COLUMNS = [
    "emp_id",
    "department",
    "seniority_level",
    "work_mode",
    "compa_ratio",
    "enps_score",
    "avg_daily_hours",
    "weekend_work_days",
    "churned_within_quarter",
    "churn_probability",
    "risk_tier",
    "model_name",
    "scored_at",
]


def _extract_feature_names(transformed_df: DataFrame, vector_col: str) -> list[str]:
    """Read Spark VectorAssembler `ml_attr` metadata to map vector slots to human labels."""
    meta = transformed_df.schema[vector_col].metadata.get("ml_attr", {})
    attrs_dict = meta.get("attrs", {})
    indexed: dict[int, str] = {}
    for attr_list in attrs_dict.values():
        for entry in attr_list:
            raw_name = str(entry["name"])
            if raw_name.endswith("_imp"):
                base = raw_name[:-4]
                label = HUMAN_FEATURE_LABELS.get(base, base)
            elif "_ohe_" in raw_name:
                prefix, level = raw_name.split("_ohe_", 1)
                label = f"{prefix}={level}"
            else:
                label = HUMAN_FEATURE_LABELS.get(raw_name, raw_name)
            indexed[int(entry["idx"])] = label
    return [indexed[i] for i in sorted(indexed)]


def _compute_feature_importances(
    model_name: str,
    model_stage,
    feature_names: list[str],
) -> list[tuple[str, float]]:
    """Return normalized `(feature_name, importance)` pairs sorted descending."""
    if hasattr(model_stage, "featureImportances"):
        raw_weights = [float(v) for v in model_stage.featureImportances.toArray()]
    elif hasattr(model_stage, "coefficients"):
        raw_weights = [abs(float(v)) for v in model_stage.coefficients.toArray()]
    else:
        raw_weights = [0.0 for _ in feature_names]

    total = sum(raw_weights)
    if total > 0.0:
        norm = [w / total for w in raw_weights]
    else:
        norm = [0.0 for _ in raw_weights]

    pairs = [
        (name, round(weight, 6))
        for name, weight in zip(feature_names, norm, strict=False)
        if not name.endswith("=__unknown")
    ]
    pairs.sort(key=lambda item: (-item[1], item[0]))
    return pairs


def _build_preprocess_stages() -> list:
    """Build leak-free Spark MLlib preprocessing stages (fit only on train_df)."""
    imputed_cols = [f"{c}_imp" for c in NUMERIC_FEATURES]
    imputer = Imputer(
        strategy="median",
        inputCols=list(NUMERIC_FEATURES),
        outputCols=imputed_cols,
    )
    indexers = [
        StringIndexer(
            inputCol=c,
            outputCol=f"{c}_idx",
            handleInvalid="keep",
            stringOrderType="alphabetAsc",
        )
        for c in CATEGORICAL_FEATURES
    ]
    encoder = OneHotEncoder(
        inputCols=[f"{c}_idx" for c in CATEGORICAL_FEATURES],
        outputCols=[f"{c}_ohe" for c in CATEGORICAL_FEATURES],
        dropLast=False,
        handleInvalid="keep",
    )
    assembler = VectorAssembler(
        inputCols=imputed_cols + [f"{c}_ohe" for c in CATEGORICAL_FEATURES],
        outputCol="_raw_features",
        handleInvalid="keep",
    )
    scaler = StandardScaler(
        inputCol="_raw_features",
        outputCol="_scaled_features",
        withMean=True,
        withStd=True,
    )
    return [imputer, *indexers, encoder, assembler, scaler]


def train_churn_model(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
    *,
    seed: int = 42,
) -> tuple[DataFrame, DataFrame, DataFrame]:
    """Train Spark MLlib churn models on `gold_employee_churn_features` and save Gold outputs."""
    iso_date = parse_batch_date(batch_date).isoformat()
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)
    resolved_run_id = run_id or f"bonus-churn-ml-{iso_date}-{uuid.uuid4().hex[:8]}"
    now_utc = datetime.now(timezone.utc)

    features_path = join_path(resolved_lakehouse, "gold", "gold_employee_churn_features")
    metrics_path = join_path(resolved_lakehouse, "gold", "gold_churn_model_metrics")
    importance_path = join_path(resolved_lakehouse, "gold", "gold_churn_feature_importance")
    predictions_path = join_path(resolved_lakehouse, "gold", "gold_churn_predictions")
    audit_path = join_path(resolved_lakehouse, "dq", "dq_audit_results")

    raw_df = spark.read.format("delta").load(features_path)

    # Prepare numeric casts & missingness indicator without touching future/target leakage.
    prepped_df = raw_df.withColumn(
        "responded_wave1",
        F.when(F.col("enps_score").isNotNull(), F.lit(1.0)).otherwise(F.lit(0.0)),
    ).withColumn("_label", F.col("churned_within_quarter").cast("double"))

    for col_name in NUMERIC_FEATURES:
        prepped_df = prepped_df.withColumn(col_name, F.col(col_name).cast("double"))
    for col_name in CATEGORICAL_FEATURES:
        prepped_df = prepped_df.withColumn(col_name, F.coalesce(F.col(col_name), F.lit("Unknown")))

    # Deterministic 80/20 stratified split by `churned_within_quarter`.
    strat_window = Window.partitionBy("_label").orderBy(F.xxhash64(F.lit(seed), F.col("emp_id")))
    split_df = prepped_df.withColumn("_strat_rn", F.row_number().over(strat_window)).persist()

    try:
        total_rows = split_df.count()
        pos_total = split_df.filter(F.col("_label") == 1.0).count()
        if pos_total < 2 or pos_total == total_rows:
            raise ValueError(
                f"Cannot train binary churn classifier: need >=2 positives and >=1 negative "
                f"(found {pos_total} positives out of {total_rows} rows)."
            )

        val_base_df = split_df.filter((F.col("_strat_rn") % 5) == 0).drop("_strat_rn")
        train_base_df = split_df.filter((F.col("_strat_rn") % 5) != 0).drop("_strat_rn")

        train_rows = train_base_df.count()
        val_rows = val_base_df.count()
        train_pos = train_base_df.filter(F.col("_label") == 1.0).count()
        train_neg = max(1, train_rows - train_pos)
        pos_weight = float(train_neg) / float(max(1, train_pos))
        positive_rate = round(pos_total / float(total_rows), 4)

        train_weighted_df = train_base_df.withColumn(
            "_class_weight",
            F.when(F.col("_label") == 1.0, F.lit(pos_weight)).otherwise(F.lit(1.0)),
        ).persist()
        val_weighted_df = val_base_df.withColumn("_class_weight", F.lit(1.0)).persist()

        try:
            preprocess_stages = _build_preprocess_stages()
            candidates: list[tuple[str, object]] = [
                (
                    "LogisticRegression",
                    LogisticRegression(
                        featuresCol="_scaled_features",
                        labelCol="_label",
                        weightCol="_class_weight",
                        regParam=0.5,
                        elasticNetParam=0.3,
                        maxIter=100,
                    ),
                ),
                (
                    "RandomForest",
                    RandomForestClassifier(
                        featuresCol="_raw_features",
                        labelCol="_label",
                        weightCol="_class_weight",
                        numTrees=100,
                        maxDepth=3,
                        minInstancesPerNode=15,
                        featureSubsetStrategy="sqrt",
                        seed=seed,
                    ),
                ),
                (
                    "GBTClassifier",
                    GBTClassifier(
                        featuresCol="_raw_features",
                        labelCol="_label",
                        weightCol="_class_weight",
                        maxIter=30,
                        maxDepth=3,
                        stepSize=0.05,
                        minInstancesPerNode=15,
                        seed=seed,
                    ),
                ),
            ]

            roc_eval = BinaryClassificationEvaluator(
                labelCol="_label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
            )
            pr_eval = BinaryClassificationEvaluator(
                labelCol="_label", rawPredictionCol="rawPrediction", metricName="areaUnderPR"
            )

            evaluated_models: list[dict] = []
            for model_name, estimator in candidates:
                pipeline = Pipeline(stages=[*preprocess_stages, estimator])
                fitted = pipeline.fit(train_weighted_df)
                train_preds = fitted.transform(train_weighted_df)
                val_preds = fitted.transform(val_weighted_df)

                train_roc = float(roc_eval.evaluate(train_preds))
                train_pr = float(pr_eval.evaluate(train_preds))
                val_roc = float(roc_eval.evaluate(val_preds))
                val_pr = float(pr_eval.evaluate(val_preds))

                evaluated_models.append(
                    {
                        "name": model_name,
                        "fitted": fitted,
                        "train_roc": round(train_roc, 4),
                        "train_pr": round(train_pr, 4),
                        "val_roc": round(val_roc, 4),
                        "val_pr": round(val_pr, 4),
                        "sample_transformed": val_preds,
                    }
                )

            # Pick best model by held-out validation ROC-AUC (tie-break: PR-AUC, then name).
            winner = max(
                evaluated_models,
                key=lambda m: (m["val_roc"], m["val_pr"], m["name"]),
            )
            winner_name = winner["name"]
            winner_model = winner["fitted"]

            metrics_rows = []
            for m in evaluated_models:
                is_sel = m["name"] == winner_name
                metrics_rows.append(
                    (
                        m["name"],
                        "train",
                        m["train_roc"],
                        m["train_pr"],
                        int(train_rows),
                        int(val_rows),
                        positive_rate,
                        is_sel,
                        now_utc,
                    )
                )
                metrics_rows.append(
                    (
                        m["name"],
                        "validation",
                        m["val_roc"],
                        m["val_pr"],
                        int(train_rows),
                        int(val_rows),
                        positive_rate,
                        is_sel,
                        now_utc,
                    )
                )

            metrics_df = spark.createDataFrame(metrics_rows, schema=METRICS_SCHEMA)

            feature_names = _extract_feature_names(winner["sample_transformed"], "_raw_features")
            ranked_importances = _compute_feature_importances(
                winner_name,
                winner_model.stages[-1],
                feature_names,
            )
            importance_rows = [
                (rank, feat, float(score), winner_name, now_utc)
                for rank, (feat, score) in enumerate(ranked_importances, start=1)
            ]
            importance_df = spark.createDataFrame(importance_rows, schema=IMPORTANCE_SCHEMA)

            extract_pos_prob = F.udf(
                lambda v: float(v[1]) if v is not None and len(v) > 1 else None,
                DoubleType(),
            )
            prob_window = Window.orderBy(F.col("churn_probability").asc(), F.col("emp_id").asc())
            scored_df = (
                winner_model.transform(split_df.drop("_strat_rn"))
                .withColumn(
                    "churn_probability",
                    F.round(extract_pos_prob(F.col("probability")), 4).cast("double"),
                )
                .withColumn("_risk_pct", F.percent_rank().over(prob_window))
                .withColumn(
                    "risk_tier",
                    F.when(F.col("_risk_pct") >= F.lit(0.90), F.lit("High"))
                    .when(F.col("_risk_pct") >= F.lit(0.65), F.lit("Medium"))
                    .otherwise(F.lit("Low")),
                )
                .withColumn("model_name", F.lit(winner_name))
                .withColumn("scored_at", F.current_timestamp())
                .select(*PREDICTIONS_COLUMNS)
            )

            write_delta_overwrite(metrics_df, metrics_path)
            write_delta_overwrite(importance_df, importance_path)
            write_delta_overwrite(scored_df, predictions_path)
        finally:
            train_weighted_df.unpersist()
            val_weighted_df.unpersist()
    finally:
        split_df.unpersist()

    persisted_metrics = spark.read.format("delta").load(metrics_path)
    persisted_importance = spark.read.format("delta").load(importance_path)
    persisted_predictions = spark.read.format("delta").load(predictions_path)

    pred_total = persisted_predictions.count()
    invalid_probs = persisted_predictions.filter(
        F.col("churn_probability").isNull()
        | (F.col("churn_probability") < 0.0)
        | (F.col("churn_probability") > 1.0)
    ).count()
    invalid_auc = persisted_metrics.filter(
        F.col("roc_auc").isNull() | (F.col("roc_auc") < 0.0) | (F.col("roc_auc") > 1.0)
    ).count()

    dq_results = [
        check_expected_columns(
            persisted_predictions,
            PREDICTIONS_COLUMNS,
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_churn_predictions",
        ),
        check_non_empty_partition(
            persisted_predictions,
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_churn_predictions",
        ),
        check_not_null(
            persisted_predictions,
            "emp_id",
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_churn_predictions",
        ),
        check_unique_key(
            persisted_predictions,
            ["emp_id"],
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_churn_predictions",
        ),
        build_dq_result(
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_churn_predictions",
            check_name="valid_churn_probability_bounds",
            severity="ERROR",
            passed=invalid_probs == 0,
            failed_count=invalid_probs,
            total_count=pred_total,
        ),
        build_dq_result(
            run_id=resolved_run_id,
            batch_date=iso_date,
            layer="gold",
            table_name="gold_churn_model_metrics",
            check_name="valid_roc_auc_bounds",
            severity="ERROR",
            passed=invalid_auc == 0,
            failed_count=invalid_auc,
            total_count=persisted_metrics.count(),
        ),
    ]
    write_audit_results(spark, dq_results, audit_path)
    enforce_dq_gate(dq_results)
    return persisted_metrics, persisted_importance, persisted_predictions


def run(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
    *,
    seed: int = 42,
) -> tuple[DataFrame, DataFrame, DataFrame]:
    """Train churn models and print validation ROC-AUC and top feature importances."""
    metrics_df, importance_df, predictions_df = train_churn_model(
        spark,
        batch_date=batch_date,
        lakehouse_root=lakehouse_root,
        run_id=run_id,
        seed=seed,
    )
    selected = metrics_df.filter(
        (F.col("is_selected") == F.lit(True)) & (F.col("split") == "validation")
    ).first()
    top5 = [
        f"{r['feature_name']} ({r['importance']:.3f})"
        for r in importance_df.orderBy("rank").limit(5).collect()
    ]
    print(
        f"Bonus churn ML complete for batch_date={batch_date}: "
        f"selected={selected['model_name']}, val_roc_auc={selected['roc_auc']:.4f}, "
        f"val_pr_auc={selected['pr_auc']:.4f}, scored={predictions_df.count()}"
    )
    print("Top 5 feature importances: " + ", ".join(top5))
    return metrics_df, importance_df, predictions_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Spark MLlib employee churn model.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("bonus-train-churn-model")
    try:
        run(spark, args.batch_date, args.lakehouse_root, args.run_id, seed=args.seed)
    finally:
        spark.stop()
