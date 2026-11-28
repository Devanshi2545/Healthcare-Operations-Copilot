"""
Healthcare Operations Copilot - Streamlit entry point (multipage).

Run locally:   streamlit run main_app.py
(Start the API first in another terminal:  python main.py)
"""

import sys
from pathlib import Path

import streamlit as st

# Make sure local modules (services.py, database.py, ...) are importable from any page.
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import services  # noqa: E402

st.set_page_config(
    page_title="Healthcare Operations Copilot",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Shared sidebar: engine + model settings (stored in st.session_state, read by services.get_backend)
with st.sidebar:
    st.markdown("### ⚙️ System Configuration")
    st.radio(
        "Execution Engine",
        [services.MODE_API, services.MODE_DIRECT],
        key="engine_mode",
        help="REST = talk to the FastAPI backend. Direct = run the Python modules inside Streamlit.",
    )
    if st.session_state.get("engine_mode", services.MODE_API) == services.MODE_API:
        st.text_input("FastAPI Base URL", value=services.DEFAULT_API_URL, key="api_url")

    st.selectbox(
        "LLM Model",
        services.MODELS,
        index=services.MODELS.index(services.DEFAULT_MODEL) if services.DEFAULT_MODEL in services.MODELS else 0,
        key="model_name",
        help="gemini-3.1-flash-lite is fastest; gemini-3.5-flash is stronger but slower.",
    )

    # Live backend status
    health = services.get_backend().health()
    if st.session_state.get("engine_mode", services.MODE_API) == services.MODE_API:
        if health["api_online"] and health["status"] == "healthy":
            st.success("🟢 FastAPI backend online")
        elif health["api_online"]:
            st.warning("🟡 FastAPI backend degraded")
        else:
            st.error("🔴 FastAPI offline - using the direct engine instead. Start it with `python main.py`.")
    st.metric("Total Records in SQLite", f"{health['row_count']:,}")
    st.caption("X-ray model: " + ("✅ found" if health["xray_model"] else "❌ xray_model.pt missing"))

# ── Pages
dashboard = st.Page("app.py", title="Dashboard", icon="🏥", default=True)
xray = st.Page("pages/xray_classifier.py", title="X-Ray Classifier", icon="🫁")

pg = st.navigation({"Main": [dashboard], "AI Diagnostics": [xray]})
pg.run()
