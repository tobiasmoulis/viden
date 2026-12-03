"""DuckDB helper utilities for reading Gold, DQ, and Quarantine Delta Lake tables."""

from __future__ import annotations

import os
from pathlib import Path

import duckdb
import pandas as pd

QUARANTINE_TABLES: tuple[str, ...] = (
    "clients",
    "employees",
    "projects",
    "timesheets",
    "invoices",
    "expenses",
    "crm_events",
    "survey_questions",
    "survey_responses",
    "survey_answers",
)


def get_lakehouse_root() -> Path:
    """Return the configured local lakehouse directory path."""
    return Path(os.getenv("LAKEHOUSE_ROOT", "./lakehouse"))


def resolve_table_path(relative_path: str) -> Path:
    """Resolve a relative layer/table path inside the lakehouse root."""
    return get_lakehouse_root() / relative_path


def table_exists(relative_path: str) -> bool:
    """Check whether a Delta Lake table exists at the given relative path."""
    table_dir = resolve_table_path(relative_path)
    return (table_dir / "_delta_log").is_dir()


def _connect_with_delta() -> duckdb.DuckDBPyConnection:
    """Open an in-memory DuckDB connection with the Delta extension loaded."""
    conn = duckdb.connect(":memory:")
    try:
        conn.execute("LOAD delta;")
    except duckdb.Error:
        conn.execute("INSTALL delta; LOAD delta;")
    return conn


def _delta_scan_sql(table_dir: Path) -> str:
    """Return a properly escaped SQL `delta_scan(...)` expression."""
    escaped = table_dir.resolve().as_posix().replace("'", "''")
    return f"delta_scan('{escaped}')"


def get_table_row_count(relative_path: str) -> int | None:
    """Return the row count of a Delta table, or None if it has not been created yet."""
    if not table_exists(relative_path):
        return None
    table_dir = resolve_table_path(relative_path)
    with _connect_with_delta() as conn:
        result = conn.execute(f"SELECT COUNT(*) FROM {_delta_scan_sql(table_dir)}").fetchone()
    return int(result[0]) if result is not None else 0


def read_delta_table(relative_path: str, limit: int | None = None) -> pd.DataFrame | None:
    """Read a Delta table into a pandas DataFrame, or return None if missing."""
    if not table_exists(relative_path):
        return None
    table_dir = resolve_table_path(relative_path)
    query = f"SELECT * FROM {_delta_scan_sql(table_dir)}"
    if limit is not None:
        query += f" LIMIT {int(limit)}"
    with _connect_with_delta() as conn:
        return conn.execute(query).df()


def read_quarantine_daily_counts() -> pd.DataFrame:
    """Return daily quarantined row counts across all existing `silver_quarantine/*` tables."""
    empty = pd.DataFrame(columns=["table_name", "batch_date", "quarantined_rows"])
    frames: list[pd.DataFrame] = []
    with _connect_with_delta() as conn:
        for table_name in QUARANTINE_TABLES:
            rel_path = f"silver_quarantine/{table_name}"
            if not table_exists(rel_path):
                continue
            scan = _delta_scan_sql(resolve_table_path(rel_path))
            try:
                df = conn.execute(
                    f"""
                    SELECT
                        CAST(_batch_date AS DATE) AS batch_date,
                        COUNT(*)::BIGINT AS quarantined_rows
                    FROM {scan}
                    GROUP BY 1
                    """
                ).df()
                if not df.empty:
                    df.insert(0, "table_name", table_name)
                    frames.append(df)
            except duckdb.Error:
                continue
    if not frames:
        return empty
    return pd.concat(frames, ignore_index=True)


def read_quarantine_reason_breakdown() -> pd.DataFrame:
    """Unnest `dq_reasons` across all existing `silver_quarantine/*` tables via DuckDB."""
    empty = pd.DataFrame(columns=["table_name", "batch_date", "dq_reason", "row_count"])
    frames: list[pd.DataFrame] = []
    with _connect_with_delta() as conn:
        for table_name in QUARANTINE_TABLES:
            rel_path = f"silver_quarantine/{table_name}"
            if not table_exists(rel_path):
                continue
            scan = _delta_scan_sql(resolve_table_path(rel_path))
            try:
                df = conn.execute(
                    f"""
                    SELECT
                        CAST(batch_date AS DATE) AS batch_date,
                        dq_reason,
                        COUNT(*)::BIGINT AS row_count
                    FROM (
                        SELECT
                            _batch_date AS batch_date,
                            UNNEST(dq_reasons) AS dq_reason
                        FROM {scan}
                    )
                    WHERE dq_reason IS NOT NULL
                    GROUP BY 1, 2
                    """
                ).df()
                if not df.empty:
                    df.insert(0, "table_name", table_name)
                    frames.append(df)
            except duckdb.Error:
                continue
    if not frames:
        return empty
    return pd.concat(frames, ignore_index=True)
