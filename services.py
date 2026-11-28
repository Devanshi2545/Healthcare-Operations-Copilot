"""
services.py - the single bridge between the Streamlit frontend and the FastAPI backend.

Every page talks to the backend ONLY through the `Backend` class here:

    backend = services.get_backend()
    backend.kpis(); backend.ask("..."); backend.xray_predict(bytes, "scan.png"); ...

Two engines, same return shapes:
  * "api"    -> HTTP calls to the FastAPI server (API_URL, default http://127.0.0.1:8000).
                If the server cannot be reached, calls transparently fall back to "direct".
  * "direct" -> calls the Python modules in-process (database.py / agent.py / xray_model.py).

Heavy modules (agent -> langchain, xray_model -> torch) are imported lazily, so a frontend that
only uses the API needs none of those packages installed.
"""

import base64
import os
from typing import Any, Dict, List, Optional

import requests

DEFAULT_API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")
MODE_API = "FastAPI Server (REST)"
MODE_DIRECT = "Direct In-Memory Engine"
MODELS = ["gemini-3.1-flash-lite", "gemini-3.5-flash"]
DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", MODELS[0])


class BackendError(Exception):
    """Raised when the backend rejects a request or cannot complete it."""


def _detail(resp: requests.Response) -> str:
    """Best-effort extraction of FastAPI's {"detail": ...} error message."""
    try:
        d = resp.json().get("detail", resp.text)
        return d if isinstance(d, str) else str(d)
    except Exception:
        return resp.text or f"HTTP {resp.status_code}"


class Backend:
    def __init__(self, mode: str = MODE_API, base_url: str = DEFAULT_API_URL):
        self.mode = mode
        self.base_url = (base_url or DEFAULT_API_URL).rstrip("/")
        self.used_fallback = False  # set True when an API call fell back to the direct engine

    # ------------------------------------------------------------------ plumbing
    def _call(self, api_fn, direct_fn):
        if self.mode == MODE_API:
            try:
                return api_fn()
            except (requests.ConnectionError, requests.Timeout):
                self.used_fallback = True  # server unreachable -> run in-process instead
        return direct_fn()

    def _get(self, path: str, timeout: float = 30) -> Any:
        r = requests.get(f"{self.base_url}{path}", timeout=timeout)
        if r.status_code >= 400:
            raise BackendError(_detail(r))
        return r.json()

    def _post(self, path: str, timeout: float = 30, **kw) -> requests.Response:
        return requests.post(f"{self.base_url}{path}", timeout=timeout, **kw)

    # ------------------------------------------------------------------ health
    def health(self) -> Dict[str, Any]:
        """{"api_online": bool|None, "status": str, "row_count": int, "xray_model": bool}"""
        if self.mode == MODE_API:
            try:
                r = requests.get(f"{self.base_url}/health", timeout=1.5)
                h = r.json()
                return {
                    "api_online": r.status_code == 200,
                    "status": h.get("status", "unknown"),
                    "row_count": h.get("row_count", 0),
                    "xray_model": h.get("xray_model_available", False),
                }
            except Exception:
                pass  # fall through to a direct DB check below
        import database

        res = database.execute_safe_query("SELECT COUNT(*) AS count FROM cleaned_records")
        ok = res["success"]
        return {
            "api_online": False if self.mode == MODE_API else None,
            "status": "healthy" if ok else "degraded",
            "row_count": res["rows"][0]["count"] if ok and res["rows"] else 0,
            "xray_model": os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "xray_model.pt")),
        }

    # ------------------------------------------------------------------ analytics
    def kpis(self) -> Dict[str, Any]:
        def direct():
            import database
            return database.get_kpi_summary()
        return self._call(lambda: self._get("/stats/kpi"), direct)

    def schema(self) -> List[Dict[str, Any]]:
        def direct():
            import database
            return database.get_schema_info()
        return self._call(lambda: self._get("/schema")["columns"], direct)

    def run_sql(self, sql: str, max_rows: int = 100) -> Dict[str, Any]:
        """Always returns {"success": bool, ...}; never raises for SQL rejections."""
        def api():
            r = self._post("/sql", json={"sql": sql, "max_rows": max_rows})
            if r.status_code == 200:
                return r.json()
            return {"success": False, "error": _detail(r), "columns": [], "rows": [], "row_count": 0}

        def direct():
            import database
            return database.execute_safe_query(sql, max_rows=max_rows)
        return self._call(api, direct)

    def outliers(self, metric: str, method: str = "iqr", multiplier: float = 1.5,
                 z_threshold: float = 3.0, top_n: int = 25) -> Dict[str, Any]:
        def api():
            r = self._post("/outliers", json={
                "metric": metric, "method": method, "multiplier": multiplier,
                "z_threshold": z_threshold, "top_n": top_n,
            })
            if r.status_code != 200:
                raise BackendError(_detail(r))
            return r.json()

        def direct():
            import database
            try:
                return database.detect_outliers(metric, method, multiplier, z_threshold, top_n)
            except ValueError as exc:
                raise BackendError(str(exc))
        return self._call(api, direct)

    # ------------------------------------------------------------------ AI copilot
    def ask(self, question: str, model: Optional[str] = None) -> Dict[str, Any]:
        """Natural-language question -> {"answer", "sql_queries", "data", "model", ...}."""
        model = model or DEFAULT_MODEL

        def api():
            r = self._post("/query", timeout=75, json={"question": question, "model": model})
            if r.status_code != 200:
                raise BackendError(f"API error ({r.status_code}): {_detail(r)}")
            return r.json()

        def direct():
            import agent
            return agent.execute_agent_query(question=question, model_name=model)

        try:
            return self._call(api, direct)
        except (BackendError, requests.RequestException) as exc:
            return {"answer": f"⚠️ {exc}", "sql_queries": [], "data": [], "model": model, "success": False}

    # ------------------------------------------------------------------ X-ray classifier
    def xray_predict(self, image_bytes: bytes, filename: str = "xray.png",
                     content_type: str = "image/png") -> Dict[str, Any]:
        """Returns the dict produced by xray_model.predict_payload (incl. gradcam_png_b64)."""
        def api():
            r = self._post("/xray/predict", timeout=180,
                           files={"file": (filename, image_bytes, content_type)})
            if r.status_code != 200:
                raise BackendError(_detail(r))
            return r.json()

        def direct():
            import io
            from PIL import Image
            try:
                from xray_model import predict_payload
            except ImportError as exc:
                raise BackendError(f"X-ray engine unavailable (missing dependency): {exc}")
            try:
                img = Image.open(io.BytesIO(image_bytes))
                img.load()
            except Exception:
                raise BackendError("Could not read the file as an image.")
            try:
                return predict_payload(img)
            except FileNotFoundError as exc:
                raise BackendError(str(exc))
        return self._call(api, direct)


def decode_png(b64: str) -> bytes:
    return base64.b64decode(b64)


# ---------------------------------------------------------------------- Streamlit glue
def get_backend() -> Backend:
    """Build a Backend from the sidebar settings stored in st.session_state (set in main_app.py)."""
    import streamlit as st

    ss = st.session_state
    return Backend(mode=ss.get("engine_mode", MODE_API), base_url=ss.get("api_url", DEFAULT_API_URL))
