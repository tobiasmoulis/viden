"""Unit and anti-leakage tests for all 5 Gold data marts and strict Gold DQ gate."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pytest
from pyspark.sql.types import (
    BooleanType,
    DateType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from dq.run_gate import run_gold_gate
from spark_jobs.common.io import write_delta_overwrite
from spark_jobs.common.spark_session import join_path
from spark_jobs.gold.build_client_engagement import (
    GOLD_CLIENT_ENGAGEMENT_COLUMNS,
    build_client_engagement,
)
from spark_jobs.gold.build_department_finance import (
    GOLD_DEPARTMENT_FINANCE_COLUMNS,
    build_department_finance,
)
from spark_jobs.gold.build_employee_churn_features import (
    GOLD_EMPLOYEE_CHURN_FEATURES_COLUMNS,
    build_employee_churn_features,
)
from spark_jobs.gold.build_hr_enps_analytics import (
    GOLD_HR_ENPS_ANALYTICS_COLUMNS,
    build_hr_enps_analytics,
)
from spark_jobs.gold.build_project_profitability import (
    GOLD_PROJECT_PROFITABILITY_COLUMNS,
    build_project_profitability,
)

SCD2_SCHEMA = StructType(
    [
        StructField("emp_id", StringType(), False),
        StructField("full_name", StringType(), True),
        StructField("department", StringType(), True),
        StructField("role", StringType(), True),
        StructField("seniority_level", StringType(), True),
        StructField("hourly_rate_eur", DoubleType(), True),
        StructField("hire_date", DateType(), True),
        StructField("last_promotion_date", DateType(), True),
        StructField("work_mode", StringType(), True),
        StructField("distance_km", DoubleType(), True),
        StructField("manager_id", StringType(), True),
        StructField("is_active", BooleanType(), True),
        StructField("termination_date", DateType(), True),
        StructField("churn_type", StringType(), True),
        StructField("valid_from", DateType(), False),
        StructField("valid_to", DateType(), False),
        StructField("is_current", BooleanType(), False),
    ]
)

TIMESHEETS_SCHEMA = StructType(
    [
        StructField("ts_id", StringType(), False),
        StructField("emp_id", StringType(), False),
        StructField("project_id", StringType(), False),
        StructField("work_date", DateType(), False),
        StructField("hours", DoubleType(), False),
        StructField("_batch_date", DateType(), False),
    ]
)

INVOICES_SCHEMA = StructType(
    [
        StructField("inv_id", StringType(), False),
        StructField("client_id", StringType(), False),
        StructField("project_id", StringType(), False),
        StructField("amount", DoubleType(), False),
        StructField("currency", StringType(), False),
        StructField("issued_date", DateType(), False),
        StructField("paid_date", DateType(), True),
        StructField("is_credit_note", BooleanType(), False),
        StructField("amount_eur", DoubleType(), False),
        StructField("net_amount_eur", DoubleType(), False),
        StructField("_batch_date", DateType(), False),
    ]
)

PROJECTS_SCHEMA = StructType(
    [
        StructField("project_id", StringType(), False),
        StructField("client_id", StringType(), False),
        StructField("budget_eur", DoubleType(), False),
        StructField("status", StringType(), False),
    ]
)

EXPENSES_SCHEMA = StructType(
    [
        StructField("exp_id", StringType(), False),
        StructField("department", StringType(), False),
        StructField("category", StringType(), False),
        StructField("amount", DoubleType(), False),
        StructField("currency", StringType(), False),
        StructField("expense_date", DateType(), False),
        StructField("amount_eur", DoubleType(), False),
        StructField("_batch_date", DateType(), False),
    ]
)

CRM_SCHEMA = StructType(
    [
        StructField("event_id", StringType(), False),
        StructField("client_id", StringType(), False),
        StructField("client_name", StringType(), True),
        StructField("client_tier", StringType(), False),
        StructField("event_type", StringType(), False),
        StructField("event_timestamp", TimestampType(), False),
        StructField("event_date", DateType(), False),
        StructField("severity", StringType(), True),
        StructField("arr_delta_eur", DoubleType(), True),
        StructField("latency_ms", IntegerType(), True),
        StructField("_batch_date", DateType(), False),
    ]
)

RESPONSES_SCHEMA = StructType(
    [
        StructField("survey_id", StringType(), False),
        StructField("emp_id", StringType(), False),
        StructField("survey_wave", IntegerType(), False),
        StructField("submitted_at", TimestampType(), False),
        StructField("enps_score", IntegerType(), False),
        StructField("enps_category", StringType(), False),
        StructField("overall_comment", StringType(), True),
        StructField("_batch_date", DateType(), False),
    ]
)

ANSWERS_SCHEMA = StructType(
    [
        StructField("survey_id", StringType(), False),
        StructField("emp_id", StringType(), False),
        StructField("survey_wave", IntegerType(), False),
        StructField("question_id", StringType(), False),
        StructField("dimension", StringType(), False),
        StructField("numeric_score", IntegerType(), False),
        StructField("written_answer", StringType(), True),
        StructField("has_written_comment", BooleanType(), False),
        StructField("_batch_date", DateType(), False),
    ]
)


def _emp_row(
    emp_id: str,
    department: str,
    seniority: str,
    rate: float,
    valid_from: date,
    valid_to: date,
    *,
    is_current: bool = True,
    is_active: bool = True,
    work_mode: str = "Hybrid",
    distance_km: float = 12.5,
    hire_date: date = date(2023, 1, 17),
    last_promo: date = date(2025, 1, 17),
    manager_id: str | None = "MGR_1",
    termination_date: date | None = None,
    churn_type: str | None = None,
) -> tuple:
    return (
        emp_id,
        f"Name {emp_id}",
        department,
        "Consultant",
        seniority,
        rate,
        hire_date,
        last_promo,
        work_mode,
        distance_km,
        manager_id,
        is_active,
        termination_date,
        churn_type,
        valid_from,
        valid_to,
        is_current,
    )


def test_gold_project_profitability_pit_scd2_no_fanout_and_credit_notes(
    spark, tmp_path: Path
) -> None:
    """Verify point-in-time SCD2 rates, zero invoice/timesheet fan-out, and safe division."""
    lh = str(tmp_path / "lakehouse")

    projects_df = spark.createDataFrame(
        [
            ("PRJ_1", "CLI_1", 10000.0, "Active"),
            ("PRJ_2", "CLI_2", 5000.0, "Active"),
            ("PRJ_3", "CLI_3", 2000.0, "Active"),
        ],
        PROJECTS_SCHEMA,
    )
    write_delta_overwrite(projects_df, join_path(lh, "silver", "silver_projects"))

    # E1 gets a mid-month rate raise from 50 EUR/h to 80 EUR/h on 2026-01-10.
    scd2_df = spark.createDataFrame(
        [
            _emp_row(
                "E1",
                "Engineering",
                "Senior",
                50.0,
                date(2026, 1, 1),
                date(2026, 1, 10),
                is_current=False,
            ),
            _emp_row(
                "E1",
                "Engineering",
                "Senior",
                80.0,
                date(2026, 1, 10),
                date(9999, 12, 31),
                is_current=True,
            ),
        ],
        SCD2_SCHEMA,
    )
    write_delta_overwrite(scd2_df, join_path(lh, "silver", "silver_employees_scd2"))

    # Multiple timesheets across the rate-change boundary + multiple invoices/credit notes.
    ts_df = spark.createDataFrame(
        [
            ("TS1", "E1", "PRJ_1", date(2026, 1, 5), 4.0, date(2026, 1, 5)),  # 4 * 50 = 200
            ("TS2", "E1", "PRJ_1", date(2026, 1, 12), 5.0, date(2026, 1, 12)),  # 5 * 80 = 400
            ("TS3", "E1", "PRJ_2", date(2026, 1, 12), 2.0, date(2026, 1, 12)),  # 2 * 80 = 160
            ("TS4", "E1", "PRJ_3", date(2026, 1, 12), 1.0, date(2026, 1, 12)),  # 1 * 80 = 80
        ],
        TIMESHEETS_SCHEMA,
    )
    write_delta_overwrite(ts_df, join_path(lh, "silver", "silver_timesheets"))

    inv_df = spark.createDataFrame(
        [
            (
                "INV1",
                "CLI_1",
                "PRJ_1",
                1000.0,
                "EUR",
                date(2026, 1, 3),
                date(2026, 1, 8),
                False,
                1000.0,
                1000.0,
                date(2026, 1, 3),
            ),
            (
                "INV2",
                "CLI_1",
                "PRJ_1",
                500.0,
                "EUR",
                date(2026, 1, 11),
                None,
                False,
                500.0,
                500.0,
                date(2026, 1, 11),
            ),
            (
                "INV3",
                "CLI_1",
                "PRJ_1",
                -200.0,
                "EUR",
                date(2026, 1, 12),
                None,
                True,
                -200.0,
                -200.0,
                date(2026, 1, 12),
            ),
            # PRJ_2 nets to exactly 0.0 -> tests safe NULL gross_margin_pct.
            (
                "INV4",
                "CLI_2",
                "PRJ_2",
                300.0,
                "EUR",
                date(2026, 1, 6),
                None,
                False,
                300.0,
                300.0,
                date(2026, 1, 6),
            ),
            (
                "INV5",
                "CLI_2",
                "PRJ_2",
                -300.0,
                "EUR",
                date(2026, 1, 7),
                None,
                True,
                -300.0,
                -300.0,
                date(2026, 1, 7),
            ),
        ],
        INVOICES_SCHEMA,
    )
    write_delta_overwrite(inv_df, join_path(lh, "silver", "silver_invoices"))

    df1 = build_project_profitability(spark, "2026-01-14", lakehouse_root=lh, run_id="prof-1")
    df2 = build_project_profitability(spark, "2026-01-14", lakehouse_root=lh, run_id="prof-2")
    assert df1.columns == GOLD_PROJECT_PROFITABILITY_COLUMNS
    assert df1.count() == df2.count() == 3

    by_prj = {r["project_id"]: r for r in df2.collect()}
    p1 = by_prj["PRJ_1"]
    assert p1["client_id"] == "CLI_1"
    assert p1["year_month"] == "2026-01"
    assert p1["invoiced_revenue_eur"] == pytest.approx(1500.0)
    assert p1["credit_notes_eur"] == pytest.approx(-200.0)
    assert p1["net_revenue_eur"] == pytest.approx(1300.0)
    assert p1["billable_hours"] == pytest.approx(9.0)
    assert p1["labor_cost_eur"] == pytest.approx(600.0)  # 4*50 + 5*80, NOT 9*80!
    assert p1["gross_margin_eur"] == pytest.approx(700.0)
    assert p1["gross_margin_pct"] == pytest.approx(53.85)
    assert p1["budget_utilization_pct"] == pytest.approx(6.0)

    p2 = by_prj["PRJ_2"]
    assert p2["net_revenue_eur"] == pytest.approx(0.0)
    assert p2["gross_margin_eur"] == pytest.approx(-160.0)
    assert p2["gross_margin_pct"] is None

    p3 = by_prj["PRJ_3"]
    assert p3["invoiced_revenue_eur"] == pytest.approx(0.0)
    assert p3["labor_cost_eur"] == pytest.approx(80.0)
    assert p3["gross_margin_pct"] is None


def test_gold_department_finance_and_client_engagement(spark, tmp_path: Path) -> None:
    """Verify departmental expenses/headcount/utilization and CRM engagement metrics."""
    lh = str(tmp_path / "lakehouse")

    # E1 transfers Engineering -> Sales on 2026-01-10; E2 stays active in Engineering.
    scd2_df = spark.createDataFrame(
        [
            _emp_row(
                "E1",
                "Engineering",
                "Mid",
                60.0,
                date(2026, 1, 1),
                date(2026, 1, 10),
                is_current=False,
            ),
            _emp_row(
                "E1",
                "Sales",
                "Mid",
                65.0,
                date(2026, 1, 10),
                date(9999, 12, 31),
                is_current=True,
            ),
            _emp_row("E2", "Engineering", "Senior", 90.0, date(2026, 1, 1), date(9999, 12, 31)),
        ],
        SCD2_SCHEMA,
    )
    write_delta_overwrite(scd2_df, join_path(lh, "silver", "silver_employees_scd2"))

    # Jan 1..14 has 10 weekdays (80h capacity per active employee at month_end 2026-01-14).
    ts_df = spark.createDataFrame(
        [
            ("TS1", "E1", "PRJ_1", date(2026, 1, 5), 20.0, date(2026, 1, 5)),  # Engineering
            ("TS2", "E1", "PRJ_1", date(2026, 1, 12), 40.0, date(2026, 1, 12)),  # Sales
            ("TS3", "E2", "PRJ_1", date(2026, 1, 6), 20.0, date(2026, 1, 6)),  # Engineering
        ],
        TIMESHEETS_SCHEMA,
    )
    write_delta_overwrite(ts_df, join_path(lh, "silver", "silver_timesheets"))

    exp_df = spark.createDataFrame(
        [
            (
                "EX1",
                "Engineering",
                "Cloud Infrastructure",
                100.0,
                "EUR",
                date(2026, 1, 5),
                100.0,
                date(2026, 1, 5),
            ),
            (
                "EX2",
                "Engineering",
                "Cloud Infrastructure",
                250.5,
                "EUR",
                date(2026, 1, 8),
                250.5,
                date(2026, 1, 8),
            ),
            (
                "EX3",
                "Sales",
                "Travel & Lodging",
                500.0,
                "EUR",
                date(2026, 1, 12),
                500.0,
                date(2026, 1, 12),
            ),
            # Future batch excluded when batch_date=2026-01-14
            (
                "EX4",
                "Sales",
                "Travel & Lodging",
                999.0,
                "EUR",
                date(2026, 1, 20),
                999.0,
                date(2026, 1, 20),
            ),
        ],
        EXPENSES_SCHEMA,
    )
    write_delta_overwrite(exp_df, join_path(lh, "silver", "silver_expenses"))

    dept_df = build_department_finance(spark, "2026-01-14", lakehouse_root=lh, run_id="dept-1")
    assert dept_df.columns == GOLD_DEPARTMENT_FINANCE_COLUMNS
    rows = {(r["department"], r["category"]): r for r in dept_df.collect()}
    eng = rows[("Engineering", "Cloud Infrastructure")]
    sales = rows[("Sales", "Travel & Lodging")]

    assert eng["total_expense_eur"] == pytest.approx(350.5)
    assert eng["expense_count"] == 2
    assert eng["headcount"] == 1  # E2 active in Engineering on 2026-01-14
    assert eng["billable_utilization_pct"] == pytest.approx(50.0)  # (20 + 20) / (1 * 10 * 8) * 100

    assert sales["total_expense_eur"] == pytest.approx(500.0)
    assert sales["expense_count"] == 1
    assert sales["headcount"] == 1  # E1 active in Sales on 2026-01-14
    assert sales["billable_utilization_pct"] == pytest.approx(50.0)  # 40 / (1 * 10 * 8) * 100

    # CRM engagement mart
    crm_df = spark.createDataFrame(
        [
            (
                "EV1",
                "VIP_CORP_001",
                "VIP",
                "Enterprise",
                "api_call",
                datetime(2026, 1, 5, 10, 0),
                date(2026, 1, 5),
                None,
                None,
                100,
                date(2026, 1, 5),
            ),
            (
                "EV2",
                "VIP_CORP_001",
                "VIP",
                "Enterprise",
                "api_call",
                datetime(2026, 1, 5, 11, 0),
                date(2026, 1, 5),
                None,
                None,
                200,
                date(2026, 1, 5),
            ),
            (
                "EV3",
                "VIP_CORP_001",
                "VIP",
                "Enterprise",
                "support_ticket",
                datetime(2026, 1, 5, 12, 0),
                date(2026, 1, 5),
                "critical",
                None,
                None,
                date(2026, 1, 5),
            ),
            (
                "EV4",
                "VIP_CORP_001",
                "VIP",
                "Enterprise",
                "support_ticket",
                datetime(2026, 1, 5, 13, 0),
                date(2026, 1, 5),
                "high",
                None,
                None,
                date(2026, 1, 5),
            ),
            (
                "EV5",
                "CLI_2",
                "Beta",
                "Standard",
                "contract_renewal",
                datetime(2026, 1, 6, 9, 0),
                date(2026, 1, 6),
                None,
                25000.0,
                None,
                date(2026, 1, 6),
            ),
            # Future batch excluded
            (
                "EV6",
                "CLI_2",
                "Beta",
                "Standard",
                "contract_renewal",
                datetime(2026, 1, 20, 9, 0),
                date(2026, 1, 20),
                None,
                99999.0,
                None,
                date(2026, 1, 20),
            ),
        ],
        CRM_SCHEMA,
    )
    write_delta_overwrite(crm_df, join_path(lh, "silver", "silver_crm_events"))

    crm_gold = build_client_engagement(spark, "2026-01-14", lakehouse_root=lh, run_id="crm-1")
    assert crm_gold.columns == GOLD_CLIENT_ENGAGEMENT_COLUMNS
    by_key = {(r["client_id"], r["event_type"], r["event_date"]): r for r in crm_gold.collect()}
    assert len(by_key) == 3

    vip_api = by_key[("VIP_CORP_001", "api_call", date(2026, 1, 5))]
    assert vip_api["event_count"] == 2
    assert vip_api["avg_api_latency_ms"] == pytest.approx(150.0)
    assert vip_api["critical_ticket_count"] == 0
    assert vip_api["pipeline_arr_delta_eur"] == pytest.approx(0.0)

    vip_tkt = by_key[("VIP_CORP_001", "support_ticket", date(2026, 1, 5))]
    assert vip_tkt["event_count"] == 2
    assert vip_tkt["avg_api_latency_ms"] is None
    assert vip_tkt["critical_ticket_count"] == 1

    cli_ren = by_key[("CLI_2", "contract_renewal", date(2026, 1, 6))]
    assert cli_ren["pipeline_arr_delta_eur"] == pytest.approx(25000.0)


def test_gold_hr_enps_analytics_formula_drivers_attrition_and_empty_prewave(
    spark, tmp_path: Path
) -> None:
    """Verify pre-wave empty handling, canonical eNPS formula, Q02-Q10 means, and attrition."""
    lh = str(tmp_path / "lakehouse")

    # 4 employees in Engineering / Senior / Remote: 1 voluntary churn, 1 involuntary churn by May.
    scd2_df = spark.createDataFrame(
        [
            _emp_row(
                "E1",
                "Engineering",
                "Senior",
                80.0,
                date(2026, 1, 1),
                date(9999, 12, 31),
                work_mode="Remote",
            ),
            _emp_row(
                "E2",
                "Engineering",
                "Senior",
                80.0,
                date(2026, 1, 1),
                date(9999, 12, 31),
                work_mode="Remote",
            ),
            _emp_row(
                "E3",
                "Engineering",
                "Senior",
                80.0,
                date(2026, 1, 1),
                date(2026, 3, 1),
                is_current=False,
                work_mode="Remote",
            ),
            _emp_row(
                "E3",
                "Engineering",
                "Senior",
                80.0,
                date(2026, 3, 1),
                date(9999, 12, 31),
                is_current=True,
                is_active=False,
                work_mode="Remote",
                termination_date=date(2026, 3, 1),
                churn_type="voluntary",
            ),
            _emp_row(
                "E4",
                "Engineering",
                "Senior",
                80.0,
                date(2026, 1, 1),
                date(2026, 4, 1),
                is_current=False,
                work_mode="Remote",
            ),
            _emp_row(
                "E4",
                "Engineering",
                "Senior",
                80.0,
                date(2026, 4, 1),
                date(9999, 12, 31),
                is_current=True,
                is_active=False,
                work_mode="Remote",
                termination_date=date(2026, 4, 1),
                churn_type="involuntary",
            ),
        ],
        SCD2_SCHEMA,
    )
    write_delta_overwrite(scd2_df, join_path(lh, "silver", "silver_employees_scd2"))

    # Responses on Wave 1 (2026-01-10): 2 Promoters, 1 Passive, 1 Detractor -> eNPS = +25.0.
    resp_df = spark.createDataFrame(
        [
            (
                "SRV-1",
                "E1",
                1,
                datetime(2026, 1, 10, 9, 0),
                10,
                "Promoter",
                "Great",
                date(2026, 1, 10),
            ),
            (
                "SRV-2",
                "E2",
                1,
                datetime(2026, 1, 10, 10, 0),
                9,
                "Promoter",
                "Good",
                date(2026, 1, 10),
            ),
            ("SRV-3", "E3", 1, datetime(2026, 1, 10, 11, 0), 7, "Passive", "Ok", date(2026, 1, 10)),
            (
                "SRV-4",
                "E4",
                1,
                datetime(2026, 1, 10, 12, 0),
                4,
                "Detractor",
                "Meh",
                date(2026, 1, 10),
            ),
        ],
        RESPONSES_SCHEMA,
    )
    write_delta_overwrite(resp_df, join_path(lh, "silver", "silver_survey_responses"))

    ans_df = spark.createDataFrame(
        [
            ("SRV-1", "E1", 1, "Q02", "work_life_balance", 5, "Nice", True, date(2026, 1, 10)),
            ("SRV-2", "E2", 1, "Q02", "work_life_balance", 3, None, False, date(2026, 1, 10)),
            ("SRV-1", "E1", 1, "Q10", "recognition", 4, None, False, date(2026, 1, 10)),
            ("SRV-4", "E4", 1, "Q10", "recognition", 2, None, False, date(2026, 1, 10)),
        ],
        ANSWERS_SCHEMA,
    )
    write_delta_overwrite(ans_df, join_path(lh, "silver", "silver_survey_answers"))

    # Pre-wave run (2026-01-05) must write empty table with exact contract schema and not fail.
    pre_df = build_hr_enps_analytics(spark, "2026-01-05", lakehouse_root=lh, run_id="hr-pre")
    assert pre_df.columns == GOLD_HR_ENPS_ANALYTICS_COLUMNS
    assert pre_df.count() == 0

    # Post-churn run (2026-05-01): 1/4 voluntary (0.25), 1/4 involuntary (0.25).
    hr_df = build_hr_enps_analytics(spark, "2026-05-01", lakehouse_root=lh, run_id="hr-post")
    assert hr_df.columns == GOLD_HR_ENPS_ANALYTICS_COLUMNS
    assert hr_df.count() == 1
    row = hr_df.first()
    assert row["respondent_count"] == 4
    assert row["enps_score"] == pytest.approx(25.0)
    assert row["avg_work_life_balance"] == pytest.approx(4.0)
    assert row["avg_recognition"] == pytest.approx(3.0)
    assert row["avg_role_clarity"] is None
    assert row["voluntary_attrition_rate"] == pytest.approx(0.25)
    assert row["involuntary_attrition_rate"] == pytest.approx(0.25)

    comments_df = spark.read.format("delta").load(join_path(lh, "gold", "gold_hr_survey_comments"))
    assert "full_name" not in comments_df.columns
    assert comments_df.count() == 1
    assert comments_df.first()["written_answer"] == "Nice"


def test_gold_employee_churn_features_zero_leakage_and_strict_gold_gate(
    spark, tmp_path: Path
) -> None:
    """Prove strict zero feature leakage past Day 17 and pass strict run_gold_gate."""
    lh = str(tmp_path / "lakehouse")

    # On Day 17 (2026-01-17): E1=50, E2=70, E3=100 in (Engineering, Senior) -> peer median = 70.0.
    # AFTER Day 17:
    # - E1 gets a raise (150) & moves to Sales on 2026-02-01, then leaves 2026-03-15 (within 90d!)
    # - E2 terminates on 2026-05-10 (OUTSIDE 90d quarter horizon ending 2026-04-17!)
    # - E3 remains active.
    scd2_df = spark.createDataFrame(
        [
            _emp_row(
                "E1",
                "Engineering",
                "Senior",
                50.0,
                date(2026, 1, 1),
                date(2026, 2, 1),
                is_current=False,
            ),
            _emp_row(
                "E1",
                "Sales",
                "Senior",
                150.0,
                date(2026, 2, 1),
                date(2026, 3, 15),
                is_current=False,
            ),
            _emp_row(
                "E1",
                "Sales",
                "Senior",
                150.0,
                date(2026, 3, 15),
                date(9999, 12, 31),
                is_current=True,
                is_active=False,
                termination_date=date(2026, 3, 15),
                churn_type="voluntary",
            ),
            _emp_row(
                "E2",
                "Engineering",
                "Senior",
                70.0,
                date(2026, 1, 1),
                date(2026, 5, 10),
                is_current=False,
            ),
            _emp_row(
                "E2",
                "Engineering",
                "Senior",
                70.0,
                date(2026, 5, 10),
                date(9999, 12, 31),
                is_current=True,
                is_active=False,
                termination_date=date(2026, 5, 10),
                churn_type="voluntary",
            ),
            _emp_row(
                "E3",
                "Engineering",
                "Senior",
                100.0,
                date(2026, 1, 1),
                date(9999, 12, 31),
                is_current=True,
                manager_id=None,
            ),
        ],
        SCD2_SCHEMA,
    )
    write_delta_overwrite(scd2_df, join_path(lh, "silver", "silver_employees_scd2"))

    # E1 works 8h on Mon 2026-01-05, 10h on Sat 2026-01-10 (before cutoff),
    # and 20h on Sat 2026-02-07 (AFTER cutoff — must NOT leak!).
    ts_df = spark.createDataFrame(
        [
            ("TS1", "E1", "PRJ_1", date(2026, 1, 5), 8.0, date(2026, 1, 5)),
            ("TS2", "E1", "PRJ_1", date(2026, 1, 10), 10.0, date(2026, 1, 10)),
            ("TS3", "E1", "PRJ_1", date(2026, 2, 7), 20.0, date(2026, 2, 7)),
            ("TS4", "E2", "PRJ_1", date(2026, 1, 6), 6.0, date(2026, 1, 6)),
        ],
        TIMESHEETS_SCHEMA,
    )
    write_delta_overwrite(ts_df, join_path(lh, "silver", "silver_timesheets"))

    # Wave 1 (2026-01-12): E1 enps=9, Q02=4; Wave 2 (2026-02-22): E1 enps=1, Q02=1 (must NOT leak!).
    resp_df = spark.createDataFrame(
        [
            (
                "SRV-W1-1",
                "E1",
                1,
                datetime(2026, 1, 12, 9, 0),
                9,
                "Promoter",
                "Ok",
                date(2026, 1, 12),
            ),
            (
                "SRV-W2-1",
                "E1",
                2,
                datetime(2026, 2, 22, 9, 0),
                1,
                "Detractor",
                "Bad",
                date(2026, 2, 22),
            ),
        ],
        RESPONSES_SCHEMA,
    )
    write_delta_overwrite(resp_df, join_path(lh, "silver", "silver_survey_responses"))

    ans_df = spark.createDataFrame(
        [
            ("SRV-W1-1", "E1", 1, "Q02", "work_life_balance", 4, None, False, date(2026, 1, 12)),
            (
                "SRV-W1-1",
                "E1",
                1,
                "Q03",
                "compensation_fairness",
                2,
                None,
                False,
                date(2026, 1, 12),
            ),
            ("SRV-W2-1", "E1", 2, "Q02", "work_life_balance", 1, None, False, date(2026, 2, 22)),
        ],
        ANSWERS_SCHEMA,
    )
    write_delta_overwrite(ans_df, join_path(lh, "silver", "silver_survey_answers"))

    # Populate minimal projects/invoices/expenses/crm to verify strict Gold gate across all 5 marts.
    write_delta_overwrite(
        spark.createDataFrame([("PRJ_1", "CLI_1", 5000.0, "Active")], PROJECTS_SCHEMA),
        join_path(lh, "silver", "silver_projects"),
    )
    write_delta_overwrite(
        spark.createDataFrame(
            [
                (
                    "INV1",
                    "CLI_1",
                    "PRJ_1",
                    1000.0,
                    "EUR",
                    date(2026, 1, 5),
                    None,
                    False,
                    1000.0,
                    1000.0,
                    date(2026, 1, 5),
                )
            ],
            INVOICES_SCHEMA,
        ),
        join_path(lh, "silver", "silver_invoices"),
    )
    write_delta_overwrite(
        spark.createDataFrame(
            [
                (
                    "EX1",
                    "Engineering",
                    "Hardware",
                    200.0,
                    "EUR",
                    date(2026, 1, 5),
                    200.0,
                    date(2026, 1, 5),
                )
            ],
            EXPENSES_SCHEMA,
        ),
        join_path(lh, "silver", "silver_expenses"),
    )
    write_delta_overwrite(
        spark.createDataFrame(
            [
                (
                    "EV1",
                    "CLI_1",
                    "Acme",
                    "Gold",
                    "api_call",
                    datetime(2026, 1, 5, 10, 0),
                    date(2026, 1, 5),
                    None,
                    None,
                    120,
                    date(2026, 1, 5),
                )
            ],
            CRM_SCHEMA,
        ),
        join_path(lh, "silver", "silver_crm_events"),
    )

    churn_df = build_employee_churn_features(
        spark, "2026-06-01", lakehouse_root=lh, run_id="churn-1"
    )
    assert churn_df.columns == GOLD_EMPLOYEE_CHURN_FEATURES_COLUMNS
    by_emp = {r["emp_id"]: r for r in churn_df.collect()}
    assert set(by_emp.keys()) == {"E1", "E2", "E3"}

    e1, e2, e3 = by_emp["E1"], by_emp["E2"], by_emp["E3"]
    # Zero leakage checks on E1:
    assert e1["department"] == "Engineering"  # NOT Sales (changed 2026-02-01)
    assert e1["compa_ratio"] == pytest.approx(round(50.0 / 70.0, 4))  # NOT 150/70
    assert e1["avg_daily_hours"] == pytest.approx(9.0)  # avg(8, 10), excludes 20h on 2026-02-07
    assert e1["weekend_work_days"] == 1  # Sat 2026-01-10 only, excludes Sat 2026-02-07
    assert e1["enps_score"] == 9  # Wave 1 only, excludes Wave 2 score=1
    assert e1["q02_score"] == 4
    assert e1["q03_score"] == 2
    assert e1["churned_within_quarter"] == 1  # terminated 2026-03-15 <= 2026-04-17

    assert e2["compa_ratio"] == pytest.approx(1.0)
    assert e2["enps_score"] is None
    assert e2["churned_within_quarter"] == 0  # terminated 2026-05-10 > 2026-04-17

    assert e3["compa_ratio"] == pytest.approx(round(100.0 / 70.0, 4))
    assert e3["avg_daily_hours"] == pytest.approx(0.0)
    assert e3["weekend_work_days"] == 0
    assert e3["churned_within_quarter"] == 0

    # Build remaining 4 Gold marts and run strict Gold DQ gate across all 5 marts.
    build_project_profitability(spark, "2026-06-01", lakehouse_root=lh, run_id="g-all")
    build_department_finance(spark, "2026-06-01", lakehouse_root=lh, run_id="g-all")
    build_client_engagement(spark, "2026-06-01", lakehouse_root=lh, run_id="g-all")
    build_hr_enps_analytics(spark, "2026-06-01", lakehouse_root=lh, run_id="g-all")

    gate_results = run_gold_gate(
        spark, "2026-06-01", lakehouse_root=lh, run_id="g-gate", strict=True
    )
    assert len(gate_results) >= 25
    assert all(r.status == "PASS" for r in gate_results)
