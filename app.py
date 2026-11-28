"""
Healthcare Operations Copilot - Executive Streamlit Dashboard
Architected with modern clinical aesthetics, executive KPI cards,
natural language Text-to-SQL chat, and interactive anomaly exploration.
"""

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import requests
import pandas as pd
import streamlit as st

# Configure page settings
# NOTE: st.set_page_config is called by main_app.py when running in multipage mode.
# Uncomment the block below only if running app.py standalone (not via main_app.py).
# st.set_page_config(
#     page_title="Healthcare Operations Copilot",
#     page_icon="🏥",
#     layout="wide",
#     initial_sidebar_state="expanded",
# )

# Ensure local imports work reliably
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import database
import agent

# ==========================================
# Custom CSS for Executive UI/UX Styling
# ==========================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Sleek KPI metric card styling */
    .metric-container {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.04);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-container:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.07);
        border-color: #CBD5E1;
    }
    .metric-label {
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748B;
        margin-bottom: 4px;
    }
    .metric-val {
        font-size: 1.85rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.2;
    }
    .metric-delta {
        font-size: 0.82rem;
        font-weight: 500;
        margin-top: 6px;
    }
    .delta-positive { color: #059669; }
    .delta-neutral { color: #0284C7; }
    
    /* Header hero */
    .hero-header {
        margin-bottom: 24px;
        padding-bottom: 16px;
        border-bottom: 1px solid #E2E8F0;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #0F172A;
        display: flex;
        align-items: center;
        gap: 12px;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: #64748B;
        margin-top: 4px;
    }
    
    /* Suggestion prompt chip */
    .prompt-chip {
        display: inline-block;
        background: #F1F5F9;
        border: 1px solid #E2E8F0;
        color: #334155;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.85rem;
        margin: 4px;
        cursor: pointer;
        transition: background 0.2s;
    }
    .prompt-chip:hover {
        background: #E2E8F0;
        color: #0F172A;
    }
    
    /* Code block container */
    .sql-badge {
        font-size: 0.75rem;
        background: #0F172A;
        color: #38BDF8;
        padding: 3px 8px;
        border-radius: 4px;
        font-family: monospace;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# Sidebar Controls & Engine Mode
# ==========================================
with st.sidebar:
    st.image(
        "https://images.unsplash.com/photo-1516549655169-df83a0774514?auto=format&fit=crop&w=400&q=80",
        use_container_width=True,
    )
    st.markdown("### ⚙️ System Configuration")

    # API Connection Mode
    api_mode = st.radio(
        "Execution Engine",
        ["FastAPI Server (REST)", "Direct In-Memory Engine"],
        help="Connect over FastAPI (http://127.0.0.1:8000) or run directly in Python memory.",
    )

    fastapi_url = "http://127.0.0.1:8000"
    is_api_healthy = False

    if api_mode == "FastAPI Server (REST)":
        fastapi_url = st.text_input("FastAPI Base URL", value="http://127.0.0.1:8000")
        try:
            resp = requests.get(f"{fastapi_url}/health", timeout=1.5)
            if resp.status_code == 200 and resp.json().get("status") == "healthy":
                is_api_healthy = True
                st.success("🟢 FastAPI Backend Online")
            else:
                st.warning("🟡 FastAPI Degraded / Not Ready")
        except Exception:
            st.error("🔴 FastAPI Offline (Switch to Direct Mode or run `python main.py`)")

    # API key is configured server-side via GOOGLE_API_KEY env variable and is
    # intentionally not exposed in the UI. Pass None so the backend uses the env key.
    api_key_input = None

    selected_model = st.selectbox(
        "LLM Model",
        ["gemini-3.1-flash-lite", "gemini-3.8-flash"],
        index=0,
        help="gemini-3.1-flash-lite is the fastest and most responsive model."
    )

    st.markdown("---")
    st.markdown("### 🗄️ Database Status")
    try:
        health = database.execute_safe_query("SELECT count(*) as count FROM cleaned_records")
        total_rows = health["rows"][0]["count"] if health["success"] else 0
        st.metric("Total Records in SQLite", f"{total_rows:,}")
    except Exception as e:
        st.error(f"DB Error: {e}")

# ==========================================
# Top Hero Header
# ==========================================
st.markdown(
    """
    <div class="hero-header">
        <div class="hero-title">
            <span>🏥</span> Healthcare Operations Copilot
        </div>
        <div class="hero-subtitle">
            Enterprise clinical analytics, safety-gated AI SQL querying, and real-time financial anomaly detection.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Tabs
tab_chat, tab_analytics, tab_anomalies, tab_sql = st.tabs(
    [
        "💬 AI Ops Copilot",
        "📊 Hospital Analytics",
        "🔍 Anomaly & Outlier Inspector",
        "🗄️ SQL Console & Schema",
    ]
)


# ==========================================
# TAB 1: AI OPS COPILOT (Natural Language Chat)
# ==========================================
with tab_chat:
    st.markdown("#### 🤖 Ask Questions in Natural Language")
    st.write(
        "Our AI agent translates clinical and operational questions into audited, read-only SQL queries."
    )

    # Prompt Suggestions
    st.markdown("**Quick Prompts (Click to Run):**")
    prompt_cols = st.columns(4)
    suggested_prompts = [
        "What is the average billing amount for patients with diabetes?",
        "Which 5 rooms have the longest average length of stay?",
        "Compare average daily cost between emergency and elective admissions",
        "Show total revenue and patient count by age group",
    ]

    selected_prompt = None
    for idx, prompt_text in enumerate(suggested_prompts):
        if prompt_cols[idx].button(prompt_text, key=f"prompt_btn_{idx}"):
            selected_prompt = prompt_text

    # Conversation state
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I am your Healthcare Operations Copilot. You can ask me any clinical, "
                    "operational, or financial question about the 54,860 patient records in the database."
                ),
                "sql": None,
                "data": None,
                "latency": None,
            }
        ]

    # Display history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sql"):
                with st.expander("🔍 View Generated SQL Statement", expanded=False):
                    st.code(msg["sql"], language="sql")
            if msg.get("data") and len(msg["data"]) > 0:
                with st.expander("📊 View Retrieved Records", expanded=False):
                    st.dataframe(pd.DataFrame(msg["data"]), use_container_width=True)
            if msg.get("latency"):
                st.caption(f"⚡ Latency: {msg['latency']}s")

    # Chat Input
    user_input = st.chat_input("Ask about hospital billing, length of stay, medical conditions...")
    query_to_run = selected_prompt or user_input

    if query_to_run:
        # Append User Message
        st.session_state.messages.append({"role": "user", "content": query_to_run})
        with st.chat_message("user"):
            st.markdown(query_to_run)

        # Generate Assistant Response
        with st.chat_message("assistant"):
            with st.spinner("Analyzing operational database..."):
                t_start = time.time()
                result = None

                # Execute via FastAPI or Direct Engine
                if api_mode == "FastAPI Server (REST)" and is_api_healthy:
                    try:
                        resp = requests.post(
                            f"{fastapi_url}/query",
                            json={
                                "question": query_to_run,
                                "api_key": api_key_input or None,
                                "model": selected_model,
                            },
                            timeout=45,
                        )
                        if resp.status_code == 200:
                            result = resp.json()
                        else:
                            st.error(f"API Error ({resp.status_code}): {resp.text}")
                    except Exception as err:
                        st.warning(f"FastAPI request failed ({err}), falling back to direct engine.")

                # Fallback to direct engine
                if not result:
                    result = agent.execute_agent_query(
                        question=query_to_run,
                        api_key=api_key_input or None,
                        model_name=selected_model,
                    )

                t_elapsed = round(time.time() - t_start, 3)

                answer_text = result.get("answer", "No answer generated.")
                sql_list = result.get("sql_queries", [])
                latest_sql = sql_list[-1] if sql_list else None
                data_records = result.get("data", [])

                st.markdown(answer_text)

                if latest_sql:
                    with st.expander("🔍 View Generated SQL Statement", expanded=True):
                        st.code(latest_sql, language="sql")

                if data_records and len(data_records) > 0:
                    df_res = pd.DataFrame(data_records)
                    with st.expander("📊 View Retrieved Records", expanded=True):
                        st.dataframe(df_res, use_container_width=True)
                        csv_data = df_res.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            label="📥 Download Data (CSV)",
                            data=csv_data,
                            file_name="query_results.csv",
                            mime="text/csv",
                        )

                st.caption(f"⚡ Latency: {t_elapsed}s | Engine: {result.get('model', 'Local')}")

                # Save to history
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer_text,
                        "sql": latest_sql,
                        "data": data_records,
                        "latency": t_elapsed,
                    }
                )


# ==========================================
# TAB 2: HOSPITAL ANALYTICS & KPIS
# ==========================================
with tab_analytics:
    st.markdown("#### 📊 Hospital Operations & Financial Overview")
    
    with st.spinner("Aggregating clinical KPIs..."):
        kpi_data = database.get_kpi_summary()
        metrics = kpi_data["metrics"]

    # 4 Executive KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f"""
            <div class="metric-container">
                <div class="metric-label">Total Patient Admissions</div>
                <div class="metric-val">{metrics['total_patients']:,}</div>
                <div class="metric-delta delta-neutral">● Verified Records</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="metric-container">
                <div class="metric-label">Total Billed Revenue</div>
                <div class="metric-val">${(metrics['total_revenue'] / 1e6):.2f}M</div>
                <div class="metric-delta delta-positive">● Avg: ${metrics['avg_billing']:,.2f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""
            <div class="metric-container">
                <div class="metric-label">Avg Length of Stay</div>
                <div class="metric-val">{metrics['avg_stay']} <span style="font-size:1.1rem;">Days</span></div>
                <div class="metric-delta delta-neutral">● Inpatient Average</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f"""
            <div class="metric-container">
                <div class="metric-label">Avg Cost Per Day</div>
                <div class="metric-val">${metrics['avg_daily_cost']:,.2f}</div>
                <div class="metric-delta delta-neutral">● Per Patient / Day</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Interactive Visualizations
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("##### 🩺 Patient Count by Medical Condition")
        cond_df = pd.DataFrame(
            list(kpi_data["conditions"].items()),
            columns=["Condition", "Patient Count"],
        ).sort_values(by="Patient Count", ascending=False)
        st.bar_chart(cond_df.set_index("Condition"), color="#0284C7")

    with chart_col2:
        st.markdown("##### 🏥 Admissions by Department Type")
        adm_df = pd.DataFrame(
            list(kpi_data["admissions"].items()),
            columns=["Admission Type", "Count"],
        ).sort_values(by="Count", ascending=False)
        st.bar_chart(adm_df.set_index("Admission Type"), color="#0EA5E9")

    chart_col3, chart_col4 = st.columns(2)

    with chart_col3:
        st.markdown("##### 🛡️ Insurance Provider Distribution")
        ins_df = pd.DataFrame(
            list(kpi_data["insurers"].items()),
            columns=["Insurance Provider", "Covered Patients"],
        ).sort_values(by="Covered Patients", ascending=False)
        st.bar_chart(ins_df.set_index("Insurance Provider"), color="#38BDF8")

    with chart_col4:
        st.markdown("##### 📈 Patient Age Distribution Summary")
        age_summary = database.execute_safe_query(
            """
            SELECT 
                CASE 
                    WHEN Age < 18 THEN '0-17 Pediatric'
                    WHEN Age BETWEEN 18 AND 35 THEN '18-35 Young Adult'
                    WHEN Age BETWEEN 36 AND 55 THEN '36-55 Middle Aged'
                    WHEN Age BETWEEN 56 AND 70 THEN '56-70 Senior'
                    ELSE '71+ Geriatric'
                END as age_bracket,
                COUNT(*) as count
            FROM cleaned_records
            GROUP BY age_bracket
            ORDER BY count DESC
            """
        )
        if age_summary["success"]:
            st.bar_chart(
                pd.DataFrame(age_summary["rows"]).set_index("age_bracket"),
                color="#6366F1",
            )


# ==========================================
# TAB 3: ANOMALY & OUTLIER INSPECTOR
# ==========================================
with tab_anomalies:
    st.markdown("#### 🔍 Financial & Operational Anomaly Detector")
    st.write(
        "Detect statistical outliers using Interquartile Range (IQR) fences or Z-Score standard deviations."
    )

    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns(4)

    with ctrl_col1:
        metric_selection = st.selectbox(
            "Numerical Metric",
            ["Billing Amount", "Cost per Day", "Length of Stay", "Age"],
            index=0,
        )
    with ctrl_col2:
        method_selection = st.selectbox(
            "Algorithm",
            ["IQR (Interquartile Range)", "Z-Score (Standard Deviations)"],
            index=0,
        )
    with ctrl_col3:
        if "IQR" in method_selection:
            multiplier = st.slider("IQR Multiplier", min_value=1.0, max_value=3.0, value=1.5, step=0.25)
            z_thresh = 3.0
        else:
            z_thresh = st.slider("Z-Score Threshold (σ)", min_value=2.0, max_value=4.0, value=3.0, step=0.25)
            multiplier = 1.5
    with ctrl_col4:
        top_n = st.slider("Display Top Outliers", min_value=5, max_value=100, value=25, step=5)

    method_key = "iqr" if "IQR" in method_selection else "zscore"

    with st.spinner("Computing statistical anomaly fences..."):
        outlier_res = database.detect_outliers(
            metric_col=metric_selection,
            method=method_key,
            iqr_multiplier=multiplier,
            z_threshold=z_thresh,
            top_n=top_n,
        )

    # Anomaly Summary Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Flagged Outliers", f"{outlier_res['outlier_count']:,}")
    m2.metric("Anomaly Rate", f"{outlier_res['outlier_percentage']}%")
    m3.metric("Cutoff Threshold", f"${outlier_res['cutoff_threshold']:,.2f}")
    m4.metric("Dataset Median", f"${outlier_res['summary']['median']:,.2f}")

    # Statistical distribution cards
    st.markdown("##### 📐 Five-Number Distribution Summary")
    s = outlier_res["summary"]
    st.markdown(
        f"""
        | Metric Min | Q1 (25th) | Median | Q3 (75th) | Max Value | Std Dev | IQR |
        | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
        | **${s.get('min', 0):,.2f}** | **${s.get('q25', 0):,.2f}** | **${s.get('median', 0):,.2f}** | **${s.get('q75', 0):,.2f}** | **${s.get('max', 0):,.2f}** | **${s.get('std', 0):,.2f}** | **${s.get('iqr', 0):,.2f}** |
        """
    )

    # Outliers Table
    st.markdown(f"##### 🚨 Top Flagged Anomalies in `{metric_selection}`")
    if outlier_res["outliers"]:
        df_outliers = pd.DataFrame(outlier_res["outliers"])
        st.dataframe(df_outliers, use_container_width=True)
        st.download_button(
            label="📥 Export Outlier Records (CSV)",
            data=df_outliers.to_csv(index=False).encode("utf-8"),
            file_name=f"anomalies_{metric_selection.lower().replace(' ', '_')}.csv",
            mime="text/csv",
        )
    else:
        st.info("No records exceeded the statistical anomaly cutoff threshold.")


# ==========================================
# TAB 4: SQL CONSOLE & SCHEMA EXPLORER
# ==========================================
with tab_sql:
    st.markdown("#### 🗄️ SQL Console & Schema Explorer")
    st.write("Directly execute audited, read-only SELECT queries or inspect database columns.")

    sql_col1, sql_col2 = st.columns([1, 2])

    with sql_col1:
        st.markdown("##### 📋 Table Columns")
        schema_cols = database.get_schema_info()
        search_term = st.text_input("Filter Columns", placeholder="e.g. Admission, Billing...")
        
        filtered_cols = [
            c for c in schema_cols if search_term.lower() in c["name"].lower()
        ] if search_term else schema_cols

        st.dataframe(
            pd.DataFrame(filtered_cols)[["name", "type"]],
            height=360,
            use_container_width=True,
        )

    with sql_col2:
        st.markdown("##### 💻 SQL Query Editor")
        sample_queries = {
            "Custom Query": "SELECT * FROM cleaned_records LIMIT 10;",
            "Average Billing by Condition": 'SELECT AVG("Billing Amount") as avg_bill, "Medical Condition_Diabetes" FROM cleaned_records GROUP BY "Medical Condition_Diabetes";',
            "Top 10 Longest Stays": 'SELECT "Room Number", Age, "Length of Stay", "Billing Amount" FROM cleaned_records ORDER BY "Length of Stay" DESC LIMIT 10;',
            "Daily Cost by Admission Type": 'SELECT "Admission Type_Emergency" as is_emergency, AVG("Cost per Day") as avg_daily_cost FROM cleaned_records GROUP BY is_emergency;',
        }

        chosen_template = st.selectbox("Load Sample Query Template", list(sample_queries.keys()))
        sql_input = st.text_area(
            "SQL Statement (Read-Only SELECT)",
            value=sample_queries[chosen_template],
            height=120,
        )

        exec_btn = st.button("🚀 Execute SQL", type="primary")

        if exec_btn:
            t0 = time.time()
            res = database.execute_safe_query(sql_input, max_rows=150)
            t_exec = round(time.time() - t0, 3)

            if res["success"]:
                st.success(f"✓ Query executed successfully in {t_exec}s — {res['row_count']} rows returned")
                if res["rows"]:
                    df_sql = pd.DataFrame(res["rows"])
                    st.dataframe(df_sql, use_container_width=True)
                    st.download_button(
                        label="📥 Download Result (CSV)",
                        data=df_sql.to_csv(index=False).encode("utf-8"),
                        file_name="sql_export.csv",
                        mime="text/csv",
                    )
            else:
                st.error(res["error"])
