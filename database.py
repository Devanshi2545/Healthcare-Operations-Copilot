"""
Database & Analytics Engine for Healthcare Ops Copilot
Provides connection lifecycle management, strict SQL safety auditing,
schema introspection, and statistical anomaly detection.
"""

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import sqlite3
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "ops_copilot.db"
CSV_PATH = BASE_DIR / "healthcare_ml_ready.csv"
TABLE_NAME = "cleaned_records"

# Strict safety rules for read-only operations
FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(drop|delete|update|insert|alter|create|replace|attach|detach|pragma|vacuum|truncate|upsert|reindex)\b",
    re.IGNORECASE,
)


def get_db_connection(read_only: bool = False) -> sqlite3.Connection:
    """
    Creates a connection to the SQLite database with row factory for dictionary-like access.

    read_only=True opens the file in SQLite's read-only mode, which is a second line of
    defence behind the SQL validator: even a query that slipped past the regex could not
    modify data.
    """
    if read_only:
        if not DB_PATH.exists():
            init_db()  # build the DB from the CSV on first use
        conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True, check_same_thread=False)
    else:
        conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(force: bool = False) -> Dict[str, Any]:
    """
    Initializes the SQLite database from healthcare_ml_ready.csv if not already populated.
    """
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Source dataset not found at {CSV_PATH}")

    conn = get_db_connection()
    try:
        # Check if table already exists and has records
        cursor = conn.cursor()
        cursor.execute(
            "SELECT count(*) FROM sqlite_master WHERE type='table' AND name=?",
            (TABLE_NAME,),
        )
        exists = cursor.fetchone()[0] > 0

        if exists and not force:
            cursor.execute(f"SELECT count(*) FROM {TABLE_NAME}")
            count = cursor.fetchone()[0]
            if count > 0:
                return {
                    "status": "already_initialized",
                    "table": TABLE_NAME,
                    "rows": count,
                }

        # Load CSV into SQLite
        df = pd.read_csv(str(CSV_PATH))
        df.to_sql(TABLE_NAME, conn, if_exists="replace", index=False, chunksize=10000)

        # Create indexes on frequently queried columns for performance
        try:
            conn.execute(
                f'CREATE INDEX IF NOT EXISTS idx_billing ON "{TABLE_NAME}" ("Billing Amount")'
            )
            conn.execute(
                f'CREATE INDEX IF NOT EXISTS idx_stay ON "{TABLE_NAME}" ("Length of Stay")'
            )
            conn.commit()
        except Exception:
            pass

        return {
            "status": "initialized",
            "table": TABLE_NAME,
            "rows": len(df),
            "columns": len(df.columns),
        }
    finally:
        conn.close()


def get_schema_info() -> List[Dict[str, Any]]:
    """Returns detailed schema metadata for the cleaned_records table."""
    conn = get_db_connection(read_only=True)
    try:
        cursor = conn.cursor()
        cursor.execute(f'PRAGMA table_info("{TABLE_NAME}")')
        rows = cursor.fetchall()
        return [
            {"cid": row["cid"], "name": row["name"], "type": row["type"]}
            for row in rows
        ]
    finally:
        conn.close()


def get_schema_text() -> str:
    """Generates an LLM-optimized schema prompt representation."""
    columns = get_schema_info()
    if not columns:
        return f'Table "{TABLE_NAME}" does not exist.'

    lines = [
        f'Database Table: "{TABLE_NAME}"',
        "Columns (Column Name | Data Type):",
    ]
    for col in columns:
        lines.append(f'  - "{col["name"]}" ({col["type"]})')

    lines.append(
        "\nDomain Notes:\n"
        "  - Binary indicator columns (e.g. 'Medical Condition_Diabetes') contain 1 (True) or 0 (False).\n"
        "  - Financial columns: 'Billing Amount' (total bill), 'Cost per Day' (daily rate).\n"
        "  - Duration: 'Length of Stay' in days.\n"
        "  - Multi-word column names MUST be enclosed in double quotes (e.g. SELECT AVG(\"Billing Amount\"))."
    )
    return "\n".join(lines)


def sanitize_and_validate_sql(query: str) -> Tuple[bool, str]:
    """
    Validates that the provided SQL query is strictly a read-only SELECT or WITH statement.
    Rejects comments, dangerous commands, and multiple statement chaining.
    """
    if not query or not query.strip():
        return False, "Query cannot be empty."

    # Strip inline and block SQL comments
    cleaned = re.sub(r"--.*$", "", query, flags=re.MULTILINE)
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.DOTALL)
    cleaned = cleaned.strip()

    if not cleaned:
        return False, "Query contains only comments or whitespace."

    # Allow one optional trailing semicolon, but disallow internal statement separators
    without_trailing = cleaned[:-1].strip() if cleaned.endswith(";") else cleaned
    if ";" in without_trailing:
        return False, "Multiple SQL statements are strictly prohibited."

    # Verify query starts with SELECT or WITH
    if not re.match(r"^(select|with)\b", without_trailing, re.IGNORECASE):
        return False, "Only read-only SELECT or WITH statements are permitted."

    # Check for forbidden mutation and administrative keywords
    match = FORBIDDEN_SQL_PATTERN.search(without_trailing)
    if match:
        return (
            False,
            f"Blocked operation: '{match.group(0)}' keyword is not allowed in read-only mode.",
        )

    return True, without_trailing


def execute_safe_query(query: str, max_rows: int = 100) -> Dict[str, Any]:
    """
    Executes a validated read-only SQL query against the database safely.
    Returns structured results with column headers, rows, and execution metadata.
    """
    is_valid, sanitized_or_error = sanitize_and_validate_sql(query)
    if not is_valid:
        return {
            "success": False,
            "error": sanitized_or_error,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "truncated": False,
        }

    conn = get_db_connection(read_only=True)
    try:
        cursor = conn.cursor()
        cursor.execute(sanitized_or_error)
        description = cursor.description

        if not description:
            return {
                "success": True,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "truncated": False,
                "sql": sanitized_or_error,
            }

        columns = [d[0] for d in description]
        fetched_rows = cursor.fetchmany(max_rows + 1)
        truncated = len(fetched_rows) > max_rows
        display_rows = fetched_rows[:max_rows]

        rows_as_dicts = [dict(zip(columns, row)) for row in display_rows]

        return {
            "success": True,
            "columns": columns,
            "rows": rows_as_dicts,
            "row_count": len(rows_as_dicts),
            "truncated": truncated,
            "sql": sanitized_or_error,
        }
    except Exception as exc:
        return {
            "success": False,
            "error": f"SQL Execution Error: {str(exc)}",
            "columns": [],
            "rows": [],
            "row_count": 0,
            "truncated": False,
            "sql": sanitized_or_error,
        }
    finally:
        conn.close()


def detect_outliers(
    metric_col: str = "Billing Amount",
    method: str = "iqr",
    iqr_multiplier: float = 1.5,
    z_threshold: float = 3.0,
    top_n: int = 25,
) -> Dict[str, Any]:
    """
    Statistical anomaly detector on numerical features using either IQR or Z-Score.
    Includes rich statistical distribution metadata for dashboard charting.
    """
    schema = {col["name"]: col["type"] for col in get_schema_info()}
    if metric_col not in schema:
        raise ValueError(
            f"Column '{metric_col}' not found. Available columns: {list(schema.keys())}"
        )

    # Select only essential contextual columns to conserve memory
    context_cols = [
        "Age",
        "Gender",
        "Room Number",
        "Length of Stay",
        "Cost per Day",
        "Billing Amount",
    ]
    selected_cols = list(dict.fromkeys([metric_col] + [c for c in context_cols if c in schema]))

    cols_sql = ", ".join([f'"{c}"' for c in selected_cols])
    query = f'SELECT rowid as record_id, {cols_sql} FROM "{TABLE_NAME}"'

    conn = get_db_connection(read_only=True)
    try:
        df = pd.read_sql_query(query, conn)
    finally:
        conn.close()

    df[metric_col] = pd.to_numeric(df[metric_col], errors="coerce")
    series = df[metric_col].dropna()
    if series.empty:
        return {
            "metric": metric_col,
            "method": method.upper(),
            "total_records": 0,
            "outlier_count": 0,
            "outlier_percentage": 0.0,
            "cutoff_threshold": 0.0,
            "summary": {
                "min": 0.0, "q25": 0.0, "median": 0.0, "mean": 0.0,
                "q75": 0.0, "max": 0.0, "std": 0.0, "iqr": 0.0,
            },
            "outliers": [],
        }

    q25 = float(series.quantile(0.25))
    q75 = float(series.quantile(0.75))
    iqr = float(q75 - q25)
    mean_val = float(series.mean())
    std_val = float(series.std(ddof=0))
    median_val = float(series.median())

    if method.lower() == "zscore":
        cutoff = mean_val + (z_threshold * std_val)
        if std_val == 0 or np.isnan(std_val):
            flagged_mask = pd.Series(False, index=df.index)
            outliers_df = df.iloc[0:0].copy()
            outliers_df["anomaly_score"] = []
        else:
            z_scores = (df[metric_col] - mean_val) / std_val
            flagged_mask = z_scores > z_threshold
            outliers_df = df[flagged_mask].copy()
            outliers_df["anomaly_score"] = z_scores[flagged_mask].round(3)
    else:  # default IQR
        cutoff = q75 + (iqr_multiplier * iqr)
        flagged_mask = df[metric_col] > cutoff
        outliers_df = df[flagged_mask].copy()
        outliers_df["anomaly_score"] = (
            (outliers_df[metric_col] - q75) / (iqr if iqr > 0 else 1.0)
        ).round(3)

    outliers_sorted = outliers_df.sort_values(by=metric_col, ascending=False).head(top_n)
    # NaN is not valid JSON; convert to None so FastAPI can serialise the response.
    outlier_records = (
        outliers_sorted.astype(object).where(outliers_sorted.notna(), None).to_dict(orient="records")
    )

    outlier_count = int(flagged_mask.sum())
    return {
        "metric": metric_col,
        "method": method.upper(),
        "total_records": int(len(df)),
        "outlier_count": outlier_count,
        "outlier_percentage": round((outlier_count / len(df)) * 100, 2),
        "cutoff_threshold": round(cutoff, 2),
        "summary": {
            "min": round(float(series.min()), 2),
            "q25": round(q25, 2),
            "median": round(median_val, 2),
            "mean": round(mean_val, 2),
            "q75": round(q75, 2),
            "max": round(float(series.max()), 2),
            "std": round(std_val, 2),
            "iqr": round(iqr, 2),
        },
        "outliers": outlier_records,
    }


def get_kpi_summary() -> Dict[str, Any]:
    """Computes high-level hospital operations KPIs for the executive dashboard."""
    conn = get_db_connection(read_only=True)
    try:
        cursor = conn.cursor()
        cursor.execute(
            f"""
            SELECT 
                COUNT(*) as total_patients,
                ROUND(AVG("Billing Amount"), 2) as avg_billing,
                ROUND(SUM("Billing Amount"), 2) as total_revenue,
                ROUND(AVG("Length of Stay"), 1) as avg_stay,
                ROUND(AVG("Cost per Day"), 2) as avg_daily_cost,
                MIN("Age") as min_age,
                MAX("Age") as max_age,
                ROUND(AVG("Age"), 1) as avg_age
            FROM "{TABLE_NAME}"
            """
        )
        base_stats = dict(cursor.fetchone())

        # Condition breakdown
        conditions = [
            "Medical Condition_Diabetes",
            "Medical Condition_Hypertension",
            "Medical Condition_Asthma",
            "Medical Condition_Arthritis",
            "Medical Condition_Cancer",
            "Medical Condition_Obesity",
        ]
        cond_stats = {}
        for c in conditions:
            cursor.execute(f'SELECT SUM("{c}") FROM "{TABLE_NAME}"')
            cond_stats[c.replace("Medical Condition_", "")] = cursor.fetchone()[0] or 0

        # Admission types
        admission_types = [
            "Admission Type_Elective",
            "Admission Type_Emergency",
            "Admission Type_Urgent",
        ]
        adm_stats = {}
        for a in admission_types:
            cursor.execute(f'SELECT SUM("{a}") FROM "{TABLE_NAME}"')
            adm_stats[a.replace("Admission Type_", "")] = cursor.fetchone()[0] or 0

        # Insurance providers
        insurers = [
            "Insurance Provider_Aetna",
            "Insurance Provider_Blue Cross",
            "Insurance Provider_Cigna",
            "Insurance Provider_Medicare",
            "Insurance Provider_UnitedHealthcare",
        ]
        ins_stats = {}
        for ins in insurers:
            cursor.execute(f'SELECT SUM("{ins}") FROM "{TABLE_NAME}"')
            ins_stats[ins.replace("Insurance Provider_", "")] = cursor.fetchone()[0] or 0

        return {
            "metrics": base_stats,
            "conditions": cond_stats,
            "admissions": adm_stats,
            "insurers": ins_stats,
        }
    finally:
        conn.close()
