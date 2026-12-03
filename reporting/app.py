"""Streamlit Reporting Layer for the CorpTech Enterprise Lakehouse.

Reads strictly from Gold data marts (`gold/*`), `dq/dq_audit_results`, and
`silver_quarantine/*` via DuckDB (`delta_scan`) — never directly from operational
Bronze or Silver tables.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from reporting.db import (
    QUARANTINE_TABLES,
    get_lakehouse_root,
    get_table_row_count,
    read_delta_table,
    read_quarantine_daily_counts,
    read_quarantine_reason_breakdown,
    table_exists,
)
from reporting.views import (
    render_crm_tab,
    render_dq_tab,
    render_finance_tab,
    render_hr_tab,
)

EXPECTED_TABLES: list[tuple[str, str, str]] = [
    ("Gold", "gold/gold_project_profitability", "Project revenue, SCD2 labor cost & margin"),
    ("Gold", "gold/gold_department_finance", "Department expenses, headcount & utilization"),
    ("Gold", "gold/gold_client_engagement", "CRM events, VIP share, API latency & ARR delta"),
    ("Gold", "gold/gold_hr_enps_analytics", "eNPS, Q02-Q10 drivers & attrition rates"),
    ("Gold", "gold/gold_employee_churn_features", "Leak-free Day 17 ML churn feature table"),
    ("Gold", "gold/gold_hr_survey_comments", "Anonymized curated written survey comments"),
    (
        "Gold (Bonus ML)",
        "gold/gold_churn_model_metrics",
        "Spark MLlib churn model ROC-AUC & PR-AUC",
    ),
    ("Gold (Bonus ML)", "gold/gold_churn_feature_importance", "Ranked ML churn risk drivers"),
    ("Gold (Bonus ML)", "gold/gold_churn_predictions", "Employee churn risk probabilities & tiers"),
    ("DQ Audit", "dq/dq_audit_results", "Pipeline data quality audit log"),
]


@st.cache_data(ttl=60, show_spinner=False)
def _load_table(relative_path: str) -> pd.DataFrame | None:
    return read_delta_table(relative_path)


@st.cache_data(ttl=60, show_spinner=False)
def _load_quarantine_daily() -> pd.DataFrame:
    return read_quarantine_daily_counts()


@st.cache_data(ttl=60, show_spinner=False)
def _load_quarantine_reasons() -> pd.DataFrame:
    return read_quarantine_reason_breakdown()


def render_overview_tab(
    prof_df: pd.DataFrame | None,
    crm_df: pd.DataFrame | None,
    audit_df: pd.DataFrame | None,
    q_daily_df: pd.DataFrame,
) -> None:
    """Render the Lakehouse status overview home page."""
    st.subheader("Lakehouse Table Availability (Gold, DQ & Quarantine)")
    st.caption(
        f"Reading Delta Lake tables via DuckDB `delta_scan` from `{get_lakehouse_root().resolve()}`"
    )

    ready_gold = sum(
        1 for layer, rel, _ in EXPECTED_TABLES if layer.startswith("Gold") and table_exists(rel)
    )
    total_gold = sum(1 for layer, _, _ in EXPECTED_TABLES if layer.startswith("Gold"))
    total_q_rows = int(q_daily_df["quarantined_rows"].sum()) if not q_daily_df.empty else 0
    total_net_rev = (
        float(prof_df["net_revenue_eur"].sum())
        if prof_df is not None and not prof_df.empty
        else 0.0
    )
    total_events = (
        int(crm_df["event_count"].sum()) if crm_df is not None and not crm_df.empty else 0
    )
    fail_checks = (
        int((audit_df["status"] == "FAIL").sum())
        if audit_df is not None and not audit_df.empty
        else 0
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Gold Tables Ready", f"{ready_gold} / {total_gold}")
    m2.metric("Total Net Revenue", f"€{total_net_rev:,.0f}")
    m3.metric("Total CRM Events", f"{total_events:,}")
    m4.metric(
        "Hard DQ Failures",
        f"{fail_checks:,}",
        delta=f"{total_q_rows:,} quarantined rows",
        delta_color="off",
    )

    rows: list[dict[str, object]] = []
    for layer, rel_path, description in EXPECTED_TABLES:
        exists = table_exists(rel_path)
        row_count = get_table_row_count(rel_path) if exists else 0
        rows.append(
            {
                "Layer": layer,
                "Table Path": rel_path,
                "Status": "Ready" if exists else "Missing",
                "Row Count": row_count or 0,
                "Purpose": description,
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with st.expander("Silver Quarantine Tables Inventory"):
        q_rows = [
            {
                "Quarantine Table": f"silver_quarantine/{tbl}",
                "Status": "Ready" if table_exists(f"silver_quarantine/{tbl}") else "Missing",
                "Quarantined Rows": get_table_row_count(f"silver_quarantine/{tbl}") or 0,
            }
            for tbl in QUARANTINE_TABLES
        ]
        st.dataframe(pd.DataFrame(q_rows), width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="CorpTech Lakehouse Analytics",
        page_icon=":bar_chart:",
        layout="wide",
    )

    st.title("CorpTech Consulting — Enterprise Lakehouse")
    st.markdown(
        "Medallion Analytics & Data Quality Reporting powered by **Streamlit + DuckDB "
        "(`delta_scan`)** reading strictly from **Gold** marts, **`dq_audit_results`**, "
        "and **`silver_quarantine/*`**."
    )

    with st.sidebar:
        st.header("Lakehouse Status")
        st.code(str(get_lakehouse_root()), language="text")
        if st.button("Refresh Data Cache", width="stretch"):
            st.cache_data.clear()
            st.rerun()
        st.divider()
        for _, rel_path, _ in EXPECTED_TABLES:
            icon = "Ready" if table_exists(rel_path) else "Missing"
            st.text(f"[{icon}] {rel_path}")

    prof_df = _load_table("gold/gold_project_profitability")
    dept_df = _load_table("gold/gold_department_finance")
    crm_df = _load_table("gold/gold_client_engagement")
    hr_df = _load_table("gold/gold_hr_enps_analytics")
    churn_df = _load_table("gold/gold_employee_churn_features")
    comments_df = _load_table("gold/gold_hr_survey_comments")
    ml_metrics_df = _load_table("gold/gold_churn_model_metrics")
    ml_imp_df = _load_table("gold/gold_churn_feature_importance")
    ml_pred_df = _load_table("gold/gold_churn_predictions")
    audit_df = _load_table("dq/dq_audit_results")
    q_daily_df = _load_quarantine_daily()
    q_reasons_df = _load_quarantine_reasons()

    tab_home, tab_finance, tab_hr, tab_crm, tab_dq = st.tabs(
        [
            "Home / Overview",
            "1. Finance & Profitability",
            "2. HR, Attrition & eNPS",
            "3. CRM Engagement",
            "4. Pipeline & DQ Health",
        ]
    )

    with tab_home:
        render_overview_tab(prof_df, crm_df, audit_df, q_daily_df)

    with tab_finance:
        render_finance_tab(prof_df, dept_df)

    with tab_hr:
        render_hr_tab(hr_df, churn_df, comments_df, ml_metrics_df, ml_imp_df, ml_pred_df)

    with tab_crm:
        render_crm_tab(crm_df)

    with tab_dq:
        render_dq_tab(audit_df, q_daily_df, q_reasons_df)


if __name__ == "__main__":
    main()
