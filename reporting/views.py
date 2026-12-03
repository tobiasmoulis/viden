"""Interactive Plotly views and pure transformation helpers for the Streamlit Reporting Layer.

All tabs read strictly from Gold marts (`gold/*`), `dq/dq_audit_results`, and
`silver_quarantine/*` — never directly from operational Bronze or Silver tables.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DRIVER_LABELS: dict[str, str] = {
    "avg_work_life_balance": "Q02 · Work-Life Balance",
    "avg_compensation_fairness": "Q03 · Compensation Fairness",
    "avg_manager_support": "Q04 · Manager Support",
    "avg_career_growth": "Q05 · Career Growth",
    "avg_role_clarity": "Q06 · Role Clarity",
    "avg_team_collaboration": "Q07 · Team Collaboration",
    "avg_tools_and_processes": "Q08 · Tools & Processes",
    "avg_leadership_vision": "Q09 · Leadership Vision",
    "avg_recognition": "Q10 · Recognition",
}

COMPA_BUCKET_ORDER: list[str] = [
    "< 0.85 (Below Market)",
    "0.85 - 0.95",
    "0.95 - 1.05 (At Market)",
    "1.05 - 1.15",
    "> 1.15 (Above Market)",
]


# ---------------------------------------------------------------------------
# Pure data-preparation helpers (tested directly in `tests/test_reporting.py`)
# ---------------------------------------------------------------------------


def summarize_project_profitability(df: pd.DataFrame) -> pd.DataFrame:
    """Roll up monthly `(project_id, year_month)` rows to an overall per-project summary."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "project_id",
                "client_id",
                "budget_eur",
                "invoiced_revenue_eur",
                "credit_notes_eur",
                "net_revenue_eur",
                "billable_hours",
                "labor_cost_eur",
                "gross_margin_eur",
                "gross_margin_pct",
                "budget_utilization_pct",
            ]
        )

    grouped = (
        df.groupby(["project_id", "client_id"], dropna=False, as_index=False)
        .agg(
            budget_eur=("budget_eur", "max"),
            invoiced_revenue_eur=("invoiced_revenue_eur", "sum"),
            credit_notes_eur=("credit_notes_eur", "sum"),
            net_revenue_eur=("net_revenue_eur", "sum"),
            billable_hours=("billable_hours", "sum"),
            labor_cost_eur=("labor_cost_eur", "sum"),
            gross_margin_eur=("gross_margin_eur", "sum"),
        )
        .copy()
    )
    grouped["gross_margin_pct"] = grouped.apply(
        lambda r: (
            round((r["gross_margin_eur"] / r["net_revenue_eur"]) * 100.0, 2)
            if r["net_revenue_eur"] != 0
            else None
        ),
        axis=1,
    )
    grouped["budget_utilization_pct"] = grouped.apply(
        lambda r: (
            round((r["labor_cost_eur"] / r["budget_eur"]) * 100.0, 2)
            if pd.notna(r["budget_eur"]) and r["budget_eur"] > 0
            else None
        ),
        axis=1,
    )
    return grouped


def assign_compa_ratio_bucket(series: pd.Series) -> pd.Series:
    """Bucket employee `compa_ratio` values into ordered compensation bands."""
    bins = [-float("inf"), 0.85, 0.95, 1.05, 1.15, float("inf")]
    return pd.cut(series, bins=bins, labels=COMPA_BUCKET_ORDER, right=False)


def compute_vip_share(
    crm_df: pd.DataFrame, vip_client_id: str = "VIP_CORP_001"
) -> tuple[int, int, float]:
    """Compute `(vip_events, total_events, vip_share_pct)` from `gold_client_engagement`."""
    if crm_df.empty:
        return 0, 0, 0.0
    total_events = int(crm_df["event_count"].sum())
    vip_events = int(crm_df.loc[crm_df["client_id"] == vip_client_id, "event_count"].sum())
    share_pct = round((vip_events / total_events) * 100.0, 2) if total_events > 0 else 0.0
    return vip_events, total_events, share_pct


def build_daily_ingested_vs_quarantined(
    audit_df: pd.DataFrame,
    quarantine_daily_df: pd.DataFrame,
) -> pd.DataFrame:
    """Combine `dq_audit_results` Silver totals with `silver_quarantine/*` daily counts."""
    columns = ["batch_date", "valid_rows", "quarantined_rows", "total_rows", "quarantine_rate_pct"]
    if audit_df.empty and quarantine_daily_df.empty:
        return pd.DataFrame(columns=columns)

    q_by_day = (
        quarantine_daily_df.assign(
            batch_date=pd.to_datetime(quarantine_daily_df["batch_date"]).dt.date
        )
        .groupby("batch_date", as_index=False)["quarantined_rows"]
        .sum()
        if not quarantine_daily_df.empty
        else pd.DataFrame(columns=["batch_date", "quarantined_rows"])
    )

    silver_ratios = (
        audit_df[
            (audit_df["layer"] == "silver") & (audit_df["check_name"] == "quarantine_ratio")
        ].assign(batch_date=pd.to_datetime(audit_df["batch_date"]).dt.date)
        if not audit_df.empty
        else pd.DataFrame()
    )
    if not silver_ratios.empty:
        ing_by_day = silver_ratios.groupby("batch_date", as_index=False).agg(
            total_rows=("total_count", "sum"), audit_quarantined=("failed_count", "sum")
        )
    else:
        ing_by_day = pd.DataFrame(columns=["batch_date", "total_rows", "audit_quarantined"])

    merged = pd.merge(ing_by_day, q_by_day, on="batch_date", how="outer").sort_values("batch_date")
    merged["quarantined_rows"] = (
        merged["quarantined_rows"].fillna(merged.get("audit_quarantined", 0)).fillna(0).astype(int)
    )
    merged["total_rows"] = merged["total_rows"].fillna(merged["quarantined_rows"]).astype(int)
    merged["valid_rows"] = (merged["total_rows"] - merged["quarantined_rows"]).clip(lower=0)
    merged["quarantine_rate_pct"] = merged.apply(
        lambda r: (
            round((r["quarantined_rows"] / r["total_rows"]) * 100.0, 2)
            if r["total_rows"] > 0
            else 0.0
        ),
        axis=1,
    )
    return merged[columns]


def _fmt_eur(value: float) -> str:
    return f"€{value:,.0f}"


# ---------------------------------------------------------------------------
# Tab 1: Finance & Project Profitability
# ---------------------------------------------------------------------------


def render_finance_tab(
    prof_df: pd.DataFrame | None,
    dept_df: pd.DataFrame | None,
) -> None:
    """Render Tab 1: Finance & Project Profitability."""
    st.subheader("1. Finance & Project Profitability")

    if prof_df is None or dept_df is None or (prof_df.empty and dept_df.empty):
        st.warning(
            "Gold finance marts (`gold_project_profitability`, `gold_department_finance`) "
            "are not populated yet."
        )
        return

    all_months = sorted(
        set(prof_df["year_month"].dropna().unique()).union(
            set(dept_df["year_month"].dropna().unique())
        )
    )
    all_depts = sorted(dept_df["department"].dropna().unique())

    f1, f2, f3 = st.columns([2, 2, 1])
    with f1:
        selected_months = st.multiselect(
            "Year-Month", options=all_months, default=all_months, key="fin_months"
        )
    with f2:
        selected_depts = st.multiselect(
            "Department (Expenses & Utilization)",
            options=all_depts,
            default=all_depts,
            key="fin_depts",
        )
    with f3:
        top_n = st.slider("Top / Bottom N Projects", min_value=5, max_value=25, value=10)

    prof_f = prof_df[prof_df["year_month"].isin(selected_months)].copy()
    dept_f = dept_df[
        dept_df["year_month"].isin(selected_months) & dept_df["department"].isin(selected_depts)
    ].copy()

    invoiced = float(prof_f["invoiced_revenue_eur"].sum())
    credit_notes = float(prof_f["credit_notes_eur"].sum())
    net_rev = float(prof_f["net_revenue_eur"].sum())
    labor_cost = float(prof_f["labor_cost_eur"].sum())
    gross_margin = float(prof_f["gross_margin_eur"].sum())
    margin_pct = (gross_margin / net_rev * 100.0) if net_rev != 0 else 0.0
    total_expenses = float(dept_f["total_expense_eur"].sum())

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Net Revenue (EUR)", _fmt_eur(net_rev), delta=f"Gross {_fmt_eur(invoiced)}")
    k2.metric("Credit Notes (EUR)", _fmt_eur(credit_notes))
    k3.metric("Point-in-Time Labor Cost", _fmt_eur(labor_cost))
    k4.metric("Gross Margin (EUR)", _fmt_eur(gross_margin), delta=f"{margin_pct:.1f}% margin")
    k5.metric("Dept Expenses (EUR)", _fmt_eur(total_expenses))

    # Row 1: Revenue vs. Credit Notes vs. Labor Cost by Month + Budget Burn
    c1, c2 = st.columns(2)
    with c1:
        monthly = (
            prof_f.groupby("year_month", as_index=False)
            .agg(
                invoiced_revenue_eur=("invoiced_revenue_eur", "sum"),
                credit_notes_eur=("credit_notes_eur", "sum"),
                net_revenue_eur=("net_revenue_eur", "sum"),
                labor_cost_eur=("labor_cost_eur", "sum"),
                gross_margin_eur=("gross_margin_eur", "sum"),
            )
            .sort_values("year_month")
        )
        melted = monthly.melt(
            id_vars="year_month",
            value_vars=[
                "invoiced_revenue_eur",
                "credit_notes_eur",
                "net_revenue_eur",
                "labor_cost_eur",
                "gross_margin_eur",
            ],
            var_name="Metric",
            value_name="EUR",
        )
        fig_rev = px.bar(
            melted,
            x="year_month",
            y="EUR",
            color="Metric",
            barmode="group",
            title="Revenue, Credit Notes, Labor Cost & Gross Margin (EUR)",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_rev.update_layout(height=360, xaxis_title="Month", yaxis_title="EUR")
        st.plotly_chart(fig_rev, width="stretch")

    proj_summary = summarize_project_profitability(prof_f)
    with c2:
        burn_df = proj_summary.dropna(subset=["budget_utilization_pct"]).sort_values(
            "budget_utilization_pct", ascending=False
        )
        fig_burn = px.histogram(
            burn_df,
            x="budget_utilization_pct",
            nbins=25,
            title="Project Budget Utilization Distribution (%)",
            labels={"budget_utilization_pct": "Budget Utilization (%)"},
            color_discrete_sequence=["#2E86AB"],
        )
        fig_burn.update_layout(height=360, yaxis_title="Projects")
        st.plotly_chart(fig_burn, width="stretch")

    # Row 2: Top N & Bottom N Gross Margin Projects
    t1, t2 = st.columns(2)
    with t1:
        top_proj = proj_summary.nlargest(top_n, "gross_margin_eur").sort_values("gross_margin_eur")
        fig_top = px.bar(
            top_proj,
            x="gross_margin_eur",
            y="project_id",
            orientation="h",
            title=f"Top {top_n} Projects by Gross Margin (EUR)",
            hover_data=["client_id", "net_revenue_eur", "labor_cost_eur", "gross_margin_pct"],
            color_discrete_sequence=["#2A9D8F"],
        )
        fig_top.update_layout(height=360, xaxis_title="Gross Margin (EUR)", yaxis_title="Project")
        st.plotly_chart(fig_top, width="stretch")

    with t2:
        bot_proj = proj_summary.nsmallest(top_n, "gross_margin_eur").sort_values(
            "gross_margin_eur", ascending=False
        )
        fig_bot = px.bar(
            bot_proj,
            x="gross_margin_eur",
            y="project_id",
            orientation="h",
            title=f"Bottom {top_n} Projects by Gross Margin (EUR)",
            hover_data=["client_id", "net_revenue_eur", "labor_cost_eur", "gross_margin_pct"],
            color_discrete_sequence=["#E76F51"],
        )
        fig_bot.update_layout(height=360, xaxis_title="Gross Margin (EUR)", yaxis_title="Project")
        st.plotly_chart(fig_bot, width="stretch")

    # Row 3: Departmental Expense Breakdown & Utilization
    d1, d2 = st.columns([3, 2])
    with d1:
        exp_dept_cat = dept_f.groupby(["department", "category"], as_index=False)[
            "total_expense_eur"
        ].sum()
        fig_exp = px.bar(
            exp_dept_cat,
            x="department",
            y="total_expense_eur",
            color="category",
            title="Departmental Expense Breakdown by Category (EUR)",
            labels={"total_expense_eur": "Expenses (EUR)", "department": "Department"},
        )
        fig_exp.update_layout(height=380)
        st.plotly_chart(fig_exp, width="stretch")

    with d2:
        st.markdown("**Department Headcount & Billable Utilization**")
        dept_util = (
            dept_f.groupby(["department", "year_month"], as_index=False)
            .agg(
                total_expense_eur=("total_expense_eur", "sum"),
                expense_count=("expense_count", "sum"),
                headcount=("headcount", "max"),
                billable_utilization_pct=("billable_utilization_pct", "mean"),
            )
            .sort_values(["year_month", "total_expense_eur"], ascending=[False, False])
        )
        st.dataframe(dept_util, width="stretch", hide_index=True, height=330)

    with st.expander("KPI Definitions (Finance & Project Profitability)"):
        st.markdown(
            "- **Net Revenue (EUR):** `invoiced_revenue_eur + credit_notes_eur` "
            "(where `credit_notes_eur <= 0`, FX-normalized via `silver_fx_rates_daily`).\n"
            "- **Point-in-Time Labor Cost (EUR):** `SUM(hours * hourly_rate_eur)` joined "
            "strictly on `ts.work_date >= emp.valid_from AND ts.work_date < emp.valid_to` "
            "from `silver_employees_scd2`.\n"
            "- **Gross Margin (%):** `(net_revenue_eur - labor_cost_eur) / net_revenue_eur * 100` "
            "(`NULL` when `net_revenue_eur = 0`).\n"
            "- **Budget Utilization (%):** `labor_cost_eur / budget_eur * 100`.\n"
            "- **Billable Utilization (%):** departmental point-in-time billable hours divided by "
            "`headcount * weekdays_in_month * 8h * 100`."
        )


# ---------------------------------------------------------------------------
# Tab 2: HR, Attrition & eNPS Pulse
# ---------------------------------------------------------------------------


def render_hr_tab(
    hr_df: pd.DataFrame | None,
    churn_df: pd.DataFrame | None,
    comments_df: pd.DataFrame | None,
    ml_metrics_df: pd.DataFrame | None = None,
    ml_imp_df: pd.DataFrame | None = None,
    ml_pred_df: pd.DataFrame | None = None,
) -> None:
    """Render Tab 2: HR, Attrition & eNPS Pulse."""
    st.subheader("2. HR, Attrition & eNPS Pulse")

    if hr_df is None or hr_df.empty:
        st.warning(
            "No records in `gold/gold_hr_enps_analytics` yet "
            "(survey Wave 1 starts on `2026-01-09`)."
        )
        return

    waves = sorted(hr_df["survey_wave"].dropna().unique().tolist())
    depts = sorted(hr_df["department"].dropna().unique().tolist())
    modes = sorted(hr_df["work_mode"].dropna().unique().tolist())
    seniorities = sorted(hr_df["seniority_level"].dropna().unique().tolist())

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        sel_waves = st.multiselect("Survey Wave", options=waves, default=waves, key="hr_waves")
    with f2:
        sel_depts = st.multiselect("Department", options=depts, default=depts, key="hr_depts")
    with f3:
        sel_modes = st.multiselect("Work Mode", options=modes, default=modes, key="hr_modes")
    with f4:
        sel_sens = st.multiselect(
            "Seniority", options=seniorities, default=seniorities, key="hr_sens"
        )

    hr_f = hr_df[
        hr_df["survey_wave"].isin(sel_waves)
        & hr_df["department"].isin(sel_depts)
        & hr_df["work_mode"].isin(sel_modes)
        & hr_df["seniority_level"].isin(sel_sens)
    ].copy()

    if hr_f.empty:
        st.info("No HR eNPS cohorts match the current filters.")
        return

    total_resp = int(hr_f["respondent_count"].sum())
    weighted_enps = (
        float((hr_f["enps_score"] * hr_f["respondent_count"]).sum()) / total_resp
        if total_resp > 0
        else 0.0
    )
    avg_vol = float(hr_f["voluntary_attrition_rate"].mean()) * 100.0
    avg_invol = float(hr_f["involuntary_attrition_rate"].mean()) * 100.0

    med_compa = None
    churn_f = None
    if churn_df is not None and not churn_df.empty:
        churn_f = churn_df[
            churn_df["department"].isin(sel_depts)
            & churn_df["work_mode"].isin(sel_modes)
            & churn_df["seniority_level"].isin(sel_sens)
        ].copy()
        if not churn_f.empty:
            med_compa = float(churn_f["compa_ratio"].median())

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Company Weighted eNPS", f"{weighted_enps:+.1f}")
    k2.metric("Survey Respondents", f"{total_resp:,}")
    k3.metric("Avg Voluntary Attrition", f"{avg_vol:.2f}%")
    k4.metric("Avg Involuntary Attrition", f"{avg_invol:.2f}%")
    k5.metric("Median Compa-Ratio", f"{med_compa:.3f}" if med_compa is not None else "N/A")

    # Row 1: Departmental eNPS & 9-Question Driver Breakdown
    c1, c2 = st.columns(2)
    with c1:
        dept_enps = (
            hr_f.assign(_w=hr_f["enps_score"] * hr_f["respondent_count"])
            .groupby("department", as_index=False)
            .agg(respondents=("respondent_count", "sum"), _w=("_w", "sum"))
        )
        dept_enps["enps_score"] = (dept_enps["_w"] / dept_enps["respondents"]).round(2)
        dept_enps = dept_enps.sort_values("enps_score")
        fig_enps = px.bar(
            dept_enps,
            x="enps_score",
            y="department",
            orientation="h",
            color="enps_score",
            color_continuous_scale="RdYlGn",
            range_color=[-100, 100],
            title="Departmental eNPS Score (-100 to +100)",
            hover_data=["respondents"],
        )
        fig_enps.add_vline(x=0, line_dash="dash", line_color="gray")
        fig_enps.update_layout(height=360, xaxis_title="eNPS Score", yaxis_title="Department")
        st.plotly_chart(fig_enps, width="stretch")

    with c2:
        driver_rows = []
        for col_name, label in DRIVER_LABELS.items():
            if col_name in hr_f.columns:
                valid = hr_f.dropna(subset=[col_name])
                if not valid.empty:
                    w_avg = float(
                        (valid[col_name] * valid["respondent_count"]).sum()
                        / valid["respondent_count"].sum()
                    )
                    driver_rows.append({"Driver": label, "Avg Score (1-5)": round(w_avg, 2)})
        drivers_df = pd.DataFrame(driver_rows).sort_values("Avg Score (1-5)")
        fig_drv = px.bar(
            drivers_df,
            x="Avg Score (1-5)",
            y="Driver",
            orientation="h",
            range_x=[0, 5],
            color="Avg Score (1-5)",
            color_continuous_scale="Blues",
            title="Driver Breakdown (Q02–Q10, Weighted Mean 1–5)",
        )
        fig_drv.update_layout(height=360)
        st.plotly_chart(fig_drv, width="stretch")

    # Row 2: Attrition by Department / Work Mode & Compa-Ratio Buckets
    a1, a2 = st.columns(2)
    with a1:
        attr_mode = (
            hr_f.groupby(["department", "work_mode"], as_index=False)
            .agg(
                voluntary_pct=("voluntary_attrition_rate", lambda s: round(s.mean() * 100.0, 2)),
                involuntary_pct=(
                    "involuntary_attrition_rate",
                    lambda s: round(s.mean() * 100.0, 2),
                ),
            )
            .sort_values("voluntary_pct", ascending=False)
        )
        fig_attr = px.bar(
            attr_mode,
            x="department",
            y="voluntary_pct",
            color="work_mode",
            barmode="group",
            title="Voluntary Attrition Rate (%) by Department & Work Mode",
            labels={"voluntary_pct": "Voluntary Attrition (%)"},
        )
        fig_attr.update_layout(height=350)
        st.plotly_chart(fig_attr, width="stretch")

    with a2:
        if churn_f is not None and not churn_f.empty:
            churn_f["compa_bucket"] = assign_compa_ratio_bucket(churn_f["compa_ratio"])
            bucket_agg = churn_f.groupby("compa_bucket", observed=False, as_index=False).agg(
                employees=("emp_id", "count"),
                churned=("churned_within_quarter", "sum"),
                avg_enps=("enps_score", "mean"),
            )
            bucket_agg["churn_rate_pct"] = bucket_agg.apply(
                lambda r: (
                    round((r["churned"] / r["employees"]) * 100.0, 2) if r["employees"] > 0 else 0.0
                ),
                axis=1,
            )
            fig_compa = go.Figure()
            fig_compa.add_trace(
                go.Bar(
                    x=bucket_agg["compa_bucket"].astype(str),
                    y=bucket_agg["employees"],
                    name="Employees",
                    marker_color="#457B9D",
                )
            )
            fig_compa.add_trace(
                go.Scatter(
                    x=bucket_agg["compa_bucket"].astype(str),
                    y=bucket_agg["churn_rate_pct"],
                    name="Quarterly Churn (%)",
                    yaxis="y2",
                    mode="lines+markers",
                    marker_color="#E63946",
                )
            )
            fig_compa.update_layout(
                title="Headcount & Quarterly Churn Rate by Compa-Ratio Bucket",
                height=350,
                yaxis={"title": "Employees"},
                yaxis2={"title": "Churn Rate (%)", "overlaying": "y", "side": "right"},
                legend={"orientation": "h", "y": -0.2},
            )
            st.plotly_chart(fig_compa, width="stretch")
        else:
            st.info("Populate `gold_employee_churn_features` to view `compa_ratio` buckets.")

    # Bonus ML Section: Predictive Churn Model (Spark MLlib)
    if (
        ml_metrics_df is not None
        and not ml_metrics_df.empty
        and ml_imp_df is not None
        and not ml_imp_df.empty
    ):
        st.divider()
        st.markdown("### Predictive Employee Churn Model (Bonus · Spark MLlib)")
        val_metrics = ml_metrics_df[ml_metrics_df["split"] == "validation"].copy()
        selected_rows = val_metrics[val_metrics["is_selected"]]
        best = selected_rows.iloc[0] if not selected_rows.empty else val_metrics.iloc[0]

        pred_f = None
        high_risk_cnt = 0
        if ml_pred_df is not None and not ml_pred_df.empty:
            pred_f = ml_pred_df[
                ml_pred_df["department"].isin(sel_depts)
                & ml_pred_df["work_mode"].isin(sel_modes)
                & ml_pred_df["seniority_level"].isin(sel_sens)
            ].copy()
            high_risk_cnt = int((pred_f["risk_tier"] == "High").sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Selected MLlib Model", str(best["model_name"]))
        m2.metric("Validation ROC-AUC", f"{float(best['roc_auc']):.4f}")
        m3.metric("Validation PR-AUC", f"{float(best['pr_auc']):.4f}")
        m4.metric(
            "High-Risk Employees (Filtered)",
            f"{high_risk_cnt:,}",
            delta=f"{float(best['positive_rate']) * 100:.2f}% quarterly base rate",
            delta_color="off",
        )

        ml_c1, ml_c2 = st.columns(2)
        with ml_c1:
            non_zero_imp = ml_imp_df[ml_imp_df["importance"] > 0]
            imp_source = non_zero_imp if not non_zero_imp.empty else ml_imp_df
            top_imp = imp_source.sort_values("rank").head(12).sort_values("importance")
            fig_imp = px.bar(
                top_imp,
                x="importance",
                y="feature_name",
                orientation="h",
                color="importance",
                color_continuous_scale="Teal",
                title=f"Top Churn Risk Drivers ({best['model_name']})",
                labels={"importance": "Normalized Importance", "feature_name": ""},
            )
            fig_imp.update_layout(height=380, yaxis_title=None)
            st.plotly_chart(fig_imp, width="stretch")

        with ml_c2:
            if pred_f is not None and not pred_f.empty:
                tier_dept = (
                    pred_f.groupby(["department", "risk_tier"], as_index=False)
                    .size()
                    .rename(columns={"size": "employees"})
                )
                fig_risk = px.bar(
                    tier_dept,
                    x="department",
                    y="employees",
                    color="risk_tier",
                    category_orders={"risk_tier": ["High", "Medium", "Low"]},
                    color_discrete_map={"High": "#E63946", "Medium": "#E9C46A", "Low": "#2A9D8F"},
                    title="Predicted Churn Risk Tiers by Department",
                    labels={"employees": "Employees", "department": "Department"},
                )
                fig_risk.update_layout(height=380)
                st.plotly_chart(fig_risk, width="stretch")

        with st.expander("Spark MLlib Model Comparison (Train vs. Validation)"):
            comp_cols = [
                "model_name",
                "split",
                "roc_auc",
                "pr_auc",
                "train_rows",
                "val_rows",
                "is_selected",
            ]
            st.dataframe(
                ml_metrics_df[comp_cols].sort_values(
                    ["split", "roc_auc"], ascending=[False, False]
                ),
                width="stretch",
                hide_index=True,
            )

    # Row 3: Filterable Written Employee Comments (from curated Gold anonymized table)
    st.markdown("### Filterable Written Employee Comments (Anonymized Gold Curated Table)")
    if comments_df is None or comments_df.empty:
        st.info(
            "No curated written comments found in `gold/gold_hr_survey_comments` yet. "
            "Run `build_hr_enps_analytics.py` to populate."
        )
    else:
        cf = comments_df[
            comments_df["survey_wave"].isin(sel_waves)
            & comments_df["department"].isin(sel_depts)
            & comments_df["work_mode"].isin(sel_modes)
            & comments_df["seniority_level"].isin(sel_sens)
        ].copy()

        c_f1, c_f2, c_f3 = st.columns([2, 2, 3])
        dims = sorted(cf["dimension"].dropna().unique().tolist())
        cats = sorted(cf["enps_category"].dropna().unique().tolist())
        with c_f1:
            sel_dims = st.multiselect("Dimension", options=dims, default=dims, key="hr_cmt_dim")
        with c_f2:
            sel_cats = st.multiselect("eNPS Category", options=cats, default=cats, key="hr_cmt_cat")
        with c_f3:
            search_text = st.text_input(
                "Search written comments", placeholder="e.g., salary, manager, remote, workload..."
            )

        cf = cf[cf["dimension"].isin(sel_dims) & cf["enps_category"].isin(sel_cats)]
        if search_text.strip():
            cf = cf[cf["written_answer"].str.contains(search_text.strip(), case=False, na=False)]

        st.caption(f"Showing {min(len(cf), 300):,} of {len(cf):,} matching written comments")
        display_cols = [
            "submitted_date",
            "survey_wave",
            "department",
            "seniority_level",
            "work_mode",
            "enps_category",
            "question_id",
            "dimension",
            "numeric_score",
            "written_answer",
        ]
        st.dataframe(
            cf[display_cols].sort_values("submitted_date", ascending=False).head(300),
            width="stretch",
            hide_index=True,
        )

    with st.expander("KPI Definitions (HR, Attrition & eNPS)"):
        st.markdown(
            "- **eNPS Score (`-100` to `+100`):** "
            "`((Promoters [9-10] / Total) - (Detractors [0-6] / Total)) * 100`.\n"
            "- **Compa-Ratio:** `hourly_rate_eur / median(hourly_rate_eur)` by "
            "`(department, seniority)` computed strictly at the Day 17 (`2026-01-17`) cutoff.\n"
            "- **Written Comments:** Curated into `gold/gold_hr_survey_comments` without PII "
            "(`full_name` omitted) so the Reporting Layer never queries Silver directly."
        )


# ---------------------------------------------------------------------------
# Tab 3: CRM Client Engagement
# ---------------------------------------------------------------------------


def render_crm_tab(crm_df: pd.DataFrame | None) -> None:
    """Render Tab 3: CRM Client Engagement."""
    st.subheader("3. CRM Client Engagement")

    if crm_df is None or crm_df.empty:
        st.warning("`gold/gold_client_engagement` is not populated yet.")
        return

    df = crm_df.copy()
    df["event_date"] = pd.to_datetime(df["event_date"]).dt.date
    min_d, max_d = df["event_date"].min(), df["event_date"].max()
    tiers = sorted(df["client_tier"].dropna().unique().tolist())
    event_types = sorted(df["event_type"].dropna().unique().tolist())

    f1, f2, f3 = st.columns([2, 2, 2])
    with f1:
        date_range = st.date_input(
            "Event Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d
        )
    with f2:
        sel_tiers = st.multiselect("Client Tier", options=tiers, default=tiers, key="crm_tiers")
    with f3:
        sel_types = st.multiselect(
            "Event Type", options=event_types, default=event_types, key="crm_types"
        )

    start_d, end_d = (
        date_range if isinstance(date_range, tuple) and len(date_range) == 2 else (min_d, max_d)
    )
    f_df = df[
        (df["event_date"] >= start_d)
        & (df["event_date"] <= end_d)
        & df["client_tier"].isin(sel_tiers)
        & df["event_type"].isin(sel_types)
    ].copy()

    if f_df.empty:
        st.info("No CRM engagement records match the selected filters.")
        return

    vip_events, total_events, vip_share = compute_vip_share(f_df)
    api_rows = f_df.dropna(subset=["avg_api_latency_ms"])
    avg_latency = (
        float((api_rows["avg_api_latency_ms"] * api_rows["event_count"]).sum())
        / float(api_rows["event_count"].sum())
        if not api_rows.empty
        else None
    )
    crit_tickets = int(f_df["critical_ticket_count"].sum())
    arr_delta = float(f_df["pipeline_arr_delta_eur"].sum())

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total CRM Events", f"{total_events:,}")
    k2.metric("VIP_CORP_001 Share", f"{vip_share:.2f}%", delta=f"{vip_events:,} events")
    k3.metric("Avg API Latency", f"{avg_latency:.1f} ms" if avg_latency is not None else "N/A")
    k4.metric("Critical Support Tickets", f"{crit_tickets:,}")
    k5.metric("Pipeline ARR Delta", _fmt_eur(arr_delta))

    # Row 1: Volume by Client Tier & Event Type + VIP Share Donut
    c1, c2 = st.columns([3, 2])
    with c1:
        tier_type = f_df.groupby(["client_tier", "event_type"], as_index=False)["event_count"].sum()
        fig_vol = px.bar(
            tier_type,
            x="client_tier",
            y="event_count",
            color="event_type",
            title="Event Volume by Client Tier & Event Type",
            labels={"event_count": "Events", "client_tier": "Client Tier"},
        )
        fig_vol.update_layout(height=360)
        st.plotly_chart(fig_vol, width="stretch")

    with c2:
        share_df = pd.DataFrame(
            [
                {"Segment": "VIP_CORP_001 (Skew Key)", "Events": vip_events},
                {"Segment": "All Other Clients", "Events": max(total_events - vip_events, 0)},
            ]
        )
        fig_vip = px.pie(
            share_df,
            names="Segment",
            values="Events",
            hole=0.45,
            title="VIP_CORP_001 Traffic Concentration",
            color_discrete_sequence=["#E63946", "#457B9D"],
        )
        fig_vip.update_layout(height=360)
        st.plotly_chart(fig_vip, width="stretch")

    # Row 2: Daily API Latency & Critical Support Ticket Trends
    t1, t2 = st.columns(2)
    with t1:
        if not api_rows.empty:
            lat_daily = (
                api_rows.assign(_w=api_rows["avg_api_latency_ms"] * api_rows["event_count"])
                .groupby("event_date", as_index=False)
                .agg(_w=("_w", "sum"), events=("event_count", "sum"))
                .sort_values("event_date")
            )
            lat_daily["avg_api_latency_ms"] = (lat_daily["_w"] / lat_daily["events"]).round(2)
            fig_lat = px.line(
                lat_daily,
                x="event_date",
                y="avg_api_latency_ms",
                markers=True,
                title="Daily Average API Latency (ms)",
                labels={"avg_api_latency_ms": "Latency (ms)", "event_date": "Date"},
                color_discrete_sequence=["#2A9D8F"],
            )
            fig_lat.update_layout(height=340)
            st.plotly_chart(fig_lat, width="stretch")
        else:
            st.info("Select `api_call` in Event Type to inspect API latency trends.")

    with t2:
        tkt_daily = (
            f_df.groupby("event_date", as_index=False)["critical_ticket_count"]
            .sum()
            .sort_values("event_date")
        )
        fig_tkt = px.bar(
            tkt_daily,
            x="event_date",
            y="critical_ticket_count",
            title="Daily Critical Support Tickets",
            labels={"critical_ticket_count": "Critical Tickets", "event_date": "Date"},
            color_discrete_sequence=["#E76F51"],
        )
        fig_tkt.update_layout(height=340)
        st.plotly_chart(fig_tkt, width="stretch")

    with st.expander("Top 10 Clients by CRM Event Volume & Skew Engineering Note"):
        top_clients = (
            f_df.groupby(["client_id", "client_tier"], as_index=False)
            .agg(
                event_count=("event_count", "sum"),
                critical_ticket_count=("critical_ticket_count", "sum"),
                pipeline_arr_delta_eur=("pipeline_arr_delta_eur", "sum"),
            )
            .sort_values("event_count", ascending=False)
            .head(10)
        )
        st.dataframe(top_clients, width="stretch", hide_index=True)
        st.caption(
            "Skew Mitigation: `silver_crm_events` uses Broadcast Hash Join (`F.broadcast`) + "
            "Spark AQE (`skewJoin.enabled=true`) to eliminate `VIP_CORP_001` shuffle skew "
            "(7.7x record skew / 8.8x tail latency reduced to 1.0x, -79% shuffle bytes)."
        )


# ---------------------------------------------------------------------------
# Tab 4: Pipeline & Data Quality Health
# ---------------------------------------------------------------------------


def render_dq_tab(
    audit_df: pd.DataFrame | None,
    quarantine_daily_df: pd.DataFrame,
    quarantine_reasons_df: pd.DataFrame,
) -> None:
    """Render Tab 4: Pipeline & Data Quality Health."""
    st.subheader("4. Pipeline & Data Quality Health")

    if audit_df is None or audit_df.empty:
        st.warning("No records found in `dq/dq_audit_results` yet.")
        return

    df = audit_df.copy()
    df["batch_date"] = pd.to_datetime(df["batch_date"]).dt.date
    min_d, max_d = df["batch_date"].min(), df["batch_date"].max()
    layers = sorted(df["layer"].dropna().unique().tolist())
    statuses = sorted(df["status"].dropna().unique().tolist())

    f1, f2, f3 = st.columns(3)
    with f1:
        date_range = st.date_input(
            "Batch Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d, key="dq_dt"
        )
    with f2:
        sel_layers = st.multiselect("Layer", options=layers, default=layers, key="dq_layers")
    with f3:
        sel_statuses = st.multiselect("Status", options=statuses, default=statuses, key="dq_stat")

    start_d, end_d = (
        date_range if isinstance(date_range, tuple) and len(date_range) == 2 else (min_d, max_d)
    )
    f_audit = df[
        (df["batch_date"] >= start_d)
        & (df["batch_date"] <= end_d)
        & df["layer"].isin(sel_layers)
        & df["status"].isin(sel_statuses)
    ].copy()

    q_daily_f = (
        quarantine_daily_df.assign(
            batch_date=pd.to_datetime(quarantine_daily_df["batch_date"]).dt.date
        )
        if not quarantine_daily_df.empty
        else quarantine_daily_df
    )
    if not q_daily_f.empty:
        q_daily_f = q_daily_f[
            (q_daily_f["batch_date"] >= start_d) & (q_daily_f["batch_date"] <= end_d)
        ]

    q_reasons_f = (
        quarantine_reasons_df.assign(
            batch_date=pd.to_datetime(quarantine_reasons_df["batch_date"]).dt.date
        )
        if not quarantine_reasons_df.empty
        else quarantine_reasons_df
    )
    if not q_reasons_f.empty:
        q_reasons_f = q_reasons_f[
            (q_reasons_f["batch_date"] >= start_d) & (q_reasons_f["batch_date"] <= end_d)
        ]

    total_checks = len(f_audit)
    pass_cnt = int((f_audit["status"] == "PASS").sum())
    warn_cnt = int((f_audit["status"] == "WARN").sum())
    fail_cnt = int((f_audit["status"] == "FAIL").sum())
    pass_rate = (pass_cnt / total_checks * 100.0) if total_checks > 0 else 0.0
    total_quarantined = int(q_daily_f["quarantined_rows"].sum()) if not q_daily_f.empty else 0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Recorded DQ Checks", f"{total_checks:,}")
    k2.metric("Pass Rate", f"{pass_rate:.1f}%")
    k3.metric("Soft Warnings (WARN)", f"{warn_cnt:,}")
    k4.metric("Hard Failures (FAIL)", f"{fail_cnt:,}")
    k5.metric("Quarantined Rows", f"{total_quarantined:,}")

    # Row 1: Daily Rows Ingested vs. Quarantined + Quarantine Breakdown by Rule & Table
    c1, c2 = st.columns(2)
    with c1:
        daily_flow = build_daily_ingested_vs_quarantined(df, q_daily_f)
        daily_flow = daily_flow[
            (daily_flow["batch_date"] >= start_d) & (daily_flow["batch_date"] <= end_d)
        ]
        if not daily_flow.empty:
            fig_flow = go.Figure()
            fig_flow.add_trace(
                go.Bar(
                    x=daily_flow["batch_date"],
                    y=daily_flow["valid_rows"],
                    name="Valid Rows (Silver)",
                    marker_color="#2A9D8F",
                )
            )
            fig_flow.add_trace(
                go.Bar(
                    x=daily_flow["batch_date"],
                    y=daily_flow["quarantined_rows"],
                    name="Quarantined Rows",
                    marker_color="#E76F51",
                )
            )
            fig_flow.update_layout(
                barmode="stack",
                title="Daily Rows Ingested vs. Quarantined",
                xaxis_title="Batch Date",
                yaxis_title="Row Count",
                height=360,
                legend={"orientation": "h", "y": -0.2},
            )
            st.plotly_chart(fig_flow, width="stretch")
        else:
            st.info("No daily ingestion/quarantine metrics in selected range.")

    with c2:
        if not q_reasons_f.empty:
            by_reason = (
                q_reasons_f.groupby(["dq_reason", "table_name"], as_index=False)["row_count"]
                .sum()
                .sort_values("row_count", ascending=True)
            )
            fig_rsn = px.bar(
                by_reason,
                x="row_count",
                y="dq_reason",
                color="table_name",
                orientation="h",
                title="Quarantine Failures by Rule & Table",
                labels={"row_count": "Quarantined Rows", "dq_reason": ""},
            )
            fig_rsn.update_layout(height=360, yaxis_title=None)
            st.plotly_chart(fig_rsn, width="stretch")
        else:
            st.success("Zero quarantined rows in the selected date range.")

    # Row 2: Pass/Warn/Fail History by Date & Layer
    hist_df = (
        f_audit.groupby(["batch_date", "status"], as_index=False)
        .size()
        .rename(columns={"size": "checks"})
        .sort_values("batch_date")
    )
    fig_hist = px.bar(
        hist_df,
        x="batch_date",
        y="checks",
        color="status",
        color_discrete_map={"PASS": "#2A9D8F", "WARN": "#E9C46A", "FAIL": "#E63946"},
        title="DQ Audit Check History (PASS / WARN / FAIL by Batch Date)",
        labels={"checks": "Checks", "batch_date": "Batch Date"},
    )
    fig_hist.update_layout(height=320)
    st.plotly_chart(fig_hist, width="stretch")

    # Interactive Audit Explorer
    st.markdown("### Audit Log Explorer (`dq/dq_audit_results`)")
    tables = sorted(f_audit["table_name"].dropna().unique().tolist())
    sel_tables = st.multiselect(
        "Filter Audit Log by Table", options=tables, default=tables, key="dq_tbls"
    )
    status_rank = {"FAIL": 0, "WARN": 1, "PASS": 2}
    log_view = (
        f_audit[f_audit["table_name"].isin(sel_tables)]
        .assign(_rank=lambda d: d["status"].map(status_rank).fillna(3))
        .sort_values(
            ["_rank", "batch_date", "layer", "table_name"], ascending=[True, False, True, True]
        )
        .drop(columns=["_rank"])
    )
    st.dataframe(log_view, width="stretch", hide_index=True, height=340)
