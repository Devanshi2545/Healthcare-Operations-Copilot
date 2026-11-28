"""
Healthcare Operations Copilot — Main Entry Point (Multipage)
Run with:  streamlit run main_app.py
"""

import streamlit as st
from pathlib import Path
import sys

# Make sure local modules are importable from here too
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

st.set_page_config(
    page_title="Healthcare Operations Copilot",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Page definitions ──────────────────────────────────────────────────────────
dashboard = st.Page("app.py",               title="Dashboard",       icon="🏥", default=True)
xray      = st.Page("pages/Customer.py",    title="X-Ray Classifier", icon="🫁")

pg = st.navigation({"Main": [dashboard], "AI Diagnostics": [xray]})
pg.run()
