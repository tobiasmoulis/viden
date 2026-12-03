"""Unit tests for Streamlit Reporting Layer helpers and Medallion read isolation."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest


def _import_reporting_views():
    pd = pytest.importorskip("pandas")
    pytest.importorskip("plotly")
    pytest.importorskip("streamlit")
    from reporting import views

    return pd, views


def test_summarize_project_profitability_rolls_up_months_safely() -> None:
    pd, views = _import_reporting_views()
    df = pd.DataFrame(
        [
            {
                "project_id": "PRJ_1",
                "client_id": "CLI_1",
                "year_month": "2026-01",
                "budget_eur": 10000.0,
                "invoiced_revenue_eur": 3000.0,
                "credit_notes_eur": -500.0,
                "net_revenue_eur": 2500.0,
                "billable_hours": 10.0,
                "labor_cost_eur": 1000.0,
                "gross_margin_eur": 1500.0,
            },
            {
                "project_id": "PRJ_1",
                "client_id": "CLI_1",
                "year_month": "2026-02",
                "budget_eur": 10000.0,
                "invoiced_revenue_eur": 2000.0,
                "credit_notes_eur": 0.0,
                "net_revenue_eur": 2000.0,
                "billable_hours": 15.0,
                "labor_cost_eur": 1500.0,
                "gross_margin_eur": 500.0,
            },
            {
                "project_id": "PRJ_2",
                "client_id": "CLI_2",
                "year_month": "2026-01",
                "budget_eur": 5000.0,
                "invoiced_revenue_eur": 0.0,
                "credit_notes_eur": 0.0,
                "net_revenue_eur": 0.0,
                "billable_hours": 4.0,
                "labor_cost_eur": 400.0,
                "gross_margin_eur": -400.0,
            },
        ]
    )
    summary = views.summarize_project_profitability(df).set_index("project_id")
    assert summary.loc["PRJ_1", "net_revenue_eur"] == pytest.approx(4500.0)
    assert summary.loc["PRJ_1", "labor_cost_eur"] == pytest.approx(2500.0)
    assert summary.loc["PRJ_1", "gross_margin_eur"] == pytest.approx(2000.0)
    assert summary.loc["PRJ_1", "gross_margin_pct"] == pytest.approx(44.44)
    assert summary.loc["PRJ_1", "budget_utilization_pct"] == pytest.approx(25.0)
    assert pd.isna(summary.loc["PRJ_2", "gross_margin_pct"])


def test_assign_compa_ratio_bucket_and_compute_vip_share() -> None:
    pd, views = _import_reporting_views()
    buckets = views.assign_compa_ratio_bucket(pd.Series([0.75, 0.90, 1.00, 1.10, 1.30]))
    assert list(buckets.astype(str)) == [
        "< 0.85 (Below Market)",
        "0.85 - 0.95",
        "0.95 - 1.05 (At Market)",
        "1.05 - 1.15",
        "> 1.15 (Above Market)",
    ]

    crm_df = pd.DataFrame(
        [
            {"client_id": "VIP_CORP_001", "event_count": 450},
            {"client_id": "CLI_0002", "event_count": 550},
        ]
    )
    vip, total, pct = views.compute_vip_share(crm_df)
    assert (vip, total, pct) == (450, 1000, 45.0)


def test_build_daily_ingested_vs_quarantined() -> None:
    pd, views = _import_reporting_views()
    audit_df = pd.DataFrame(
        [
            {
                "batch_date": date(2026, 1, 1),
                "layer": "silver",
                "check_name": "quarantine_ratio",
                "failed_count": 50,
                "total_count": 1000,
            },
            {
                "batch_date": date(2026, 1, 2),
                "layer": "silver",
                "check_name": "quarantine_ratio",
                "failed_count": 20,
                "total_count": 500,
            },
        ]
    )
    q_daily_df = pd.DataFrame(
        [
            {"table_name": "timesheets", "batch_date": date(2026, 1, 1), "quarantined_rows": 45},
            {"table_name": "invoices", "batch_date": date(2026, 1, 1), "quarantined_rows": 5},
            {"table_name": "timesheets", "batch_date": date(2026, 1, 2), "quarantined_rows": 20},
        ]
    )
    daily = views.build_daily_ingested_vs_quarantined(audit_df, q_daily_df)
    assert list(daily["quarantined_rows"]) == [50, 20]
    assert list(daily["valid_rows"]) == [950, 480]
    assert list(daily["quarantine_rate_pct"]) == [5.0, 4.0]


def test_reporting_strictly_avoids_bronze_and_operational_silver_reads() -> None:
    """Ensure reporting code never reads `bronze/*` or operational `silver/*` tables."""
    repo_root = Path(__file__).resolve().parents[1]
    reporting_dir = repo_root / "reporting"
    if not reporting_dir.is_dir():
        pytest.skip("reporting/ directory is not mounted in this container")

    for filename in ("app.py", "views.py", "db.py"):
        src = (reporting_dir / filename).read_text(encoding="utf-8")
        assert '"bronze/' not in src
        assert "'bronze/" not in src
        assert '"silver/' not in src
        assert "'silver/" not in src
