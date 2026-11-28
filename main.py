"""
FastAPI Server & CLI Entry Point for Healthcare Ops Copilot
Provides enterprise REST API endpoints for agentic Text-to-SQL,
safe SQL execution, and clinical anomaly detection.
"""

import io
import os
import sys
import argparse
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
import uvicorn
from fastapi import FastAPI, File, HTTPException, Header, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from database import (
    init_db,
    get_schema_info,
    get_schema_text,
    execute_safe_query,
    detect_outliers,
    get_kpi_summary,
    DB_PATH,
    TABLE_NAME,
)
from agent import DEFAULT_MODEL, execute_agent_query

XRAY_MODEL_FILE = Path(os.environ.get("XRAY_MODEL_PATH", Path(__file__).resolve().parent / "xray_model.pt"))
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Ensure the database is prepared when the server starts."""
    try:
        init_db(force=False)
    except Exception as exc:
        print(f"[Warning on startup] Database check failed: {exc}")
    yield


# Initialize FastAPI application
app = FastAPI(
    lifespan=lifespan,
    title="Healthcare Operations Copilot API",
    description="Enterprise REST API for AI-driven clinical & financial analytics, safety-gated SQL querying, and anomaly detection.",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Enable CORS for local Streamlit dashboard and cross-origin access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# Pydantic Request / Response Models
# ==========================================

class NaturalLanguageQueryRequest(BaseModel):
    question: str = Field(
        ...,
        examples=["What is the average Billing Amount for patients with diabetes?"],
        description="Natural language question regarding the healthcare database."
    )
    api_key: Optional[str] = Field(
        None,
        description="Optional Google Gemini API key. Overrides server environment if provided."
    )
    model: Optional[str] = Field(
        DEFAULT_MODEL,
        description="Google Gemini model identifier (e.g. gemini-3.1-flash-lite, gemini-3.5-flash)."
    )


class DirectSQLRequest(BaseModel):
    sql: str = Field(
        ...,
        examples=['SELECT "Room Number", AVG("Length of Stay") FROM cleaned_records GROUP BY "Room Number" LIMIT 5;'],
        description="Read-only SELECT SQL statement."
    )
    max_rows: Optional[int] = Field(
        100,
        ge=1,
        le=1000,
        description="Maximum number of rows to return."
    )


class OutlierDetectionRequest(BaseModel):
    metric: Optional[str] = Field(
        "Billing Amount",
        description="Numerical column to analyze for anomalies."
    )
    method: Optional[str] = Field(
        "iqr",
        pattern="^(iqr|zscore)$",
        description="Anomaly detection algorithm ('iqr' or 'zscore')."
    )
    multiplier: Optional[float] = Field(
        1.5,
        gt=0.0,
        description="IQR distance multiplier for fences (default 1.5)."
    )
    z_threshold: Optional[float] = Field(
        3.0,
        gt=0.0,
        description="Z-Score standard deviation threshold (default 3.0)."
    )
    top_n: Optional[int] = Field(
        25,
        ge=1,
        le=200,
        description="Maximum number of outliers to return."
    )


# ==========================================
# REST API Endpoints
# ==========================================

@app.get("/", tags=["Health"])
def root_status():
    """Root health and service discovery."""
    return {
        "service": "Healthcare Operations Copilot API",
        "version": "2.0.0",
        "status": "online",
        "documentation": "/docs",
        "database": str(DB_PATH.name),
        "table": TABLE_NAME,
    }


@app.get("/health", tags=["Health"])
def health_check():
    """Reports system health, database readiness, and row metrics."""
    res = execute_safe_query(f"SELECT COUNT(*) as count FROM {TABLE_NAME}")
    db_ready = res["success"]
    row_count = res["rows"][0]["count"] if db_ready and res["rows"] else 0

    return {
        "status": "healthy" if db_ready else "degraded",
        "database_exists": DB_PATH.exists(),
        "database_size_bytes": DB_PATH.stat().st_size if DB_PATH.exists() else 0,
        "table_name": TABLE_NAME,
        "row_count": row_count,
        "xray_model_available": XRAY_MODEL_FILE.exists(),
    }


@app.get("/schema", tags=["Schema & Metadata"])
def get_schema():
    """Returns database column definitions and types."""
    columns = get_schema_info()
    return {
        "table": TABLE_NAME,
        "column_count": len(columns),
        "columns": columns,
        "prompt_schema": get_schema_text(),
    }


@app.get("/stats/kpi", tags=["Analytics & KPIs"])
def get_kpi_dashboard_stats():
    """Computes high-level hospital KPIs, revenue aggregates, and demographic spreads."""
    try:
        return get_kpi_summary()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to aggregate KPIs: {str(exc)}")


@app.post("/query", tags=["AI Copilot Agent"])
def query_agent(
    payload: NaturalLanguageQueryRequest,
    x_api_key: Optional[str] = Header(None, alias="X-Google-API-Key")
):
    """
    Submits a natural language query to the LangChain AI agent.
    Performs safe SQL generation, tool execution, and returns grounded answers.
    """
    api_key = payload.api_key or x_api_key or os.environ.get("GOOGLE_API_KEY")

    result = execute_agent_query(
        question=payload.question,
        api_key=api_key,
        model_name=payload.model or DEFAULT_MODEL,
    )
    return result


@app.post("/sql", tags=["SQL Engine"])
def execute_sql(payload: DirectSQLRequest):
    """
    Directly executes an audited, read-only SELECT SQL statement.
    Protects against injection, destructive modifications, and multi-statement attacks.
    """
    result = execute_safe_query(payload.sql, max_rows=payload.max_rows or 100)
    if not result["success"]:
        raise HTTPException(status_code=400, detail=result["error"])
    return result


@app.post("/outliers", tags=["Anomaly Detection"])
def detect_metric_outliers(payload: OutlierDetectionRequest):
    """
    Runs statistical outlier detection (IQR or Z-Score) on any numeric metric column.
    """
    try:
        return detect_outliers(
            metric_col=payload.metric or "Billing Amount",
            method=payload.method or "iqr",
            iqr_multiplier=payload.multiplier or 1.5,
            z_threshold=payload.z_threshold or 3.0,
            top_n=payload.top_n or 25,
        )
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Outlier computation failed: {str(exc)}")


@app.get("/xray/info", tags=["X-Ray Classifier"])
def xray_info():
    """Reports whether the X-ray model weights are present on the server."""
    return {
        "model_file": XRAY_MODEL_FILE.name,
        "available": XRAY_MODEL_FILE.exists(),
        "architecture": "DenseNet121 (transfer learning) + Grad-CAM",
    }


@app.post("/xray/predict", tags=["X-Ray Classifier"])
async def xray_predict(file: UploadFile = File(...)):
    """
    Classifies an uploaded chest X-ray (NORMAL vs PNEUMONIA) and returns class probabilities
    plus a Grad-CAM overlay as a base64-encoded PNG.
    Research/education prototype - not a medical device.
    """
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Please upload an image file (PNG or JPEG).")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image too large (max 10 MB).")

    try:
        from PIL import Image

        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the file as an image.")

    try:
        # Imported lazily so the rest of the API still works if PyTorch is not installed.
        from xray_model import predict_payload

        return await run_in_threadpool(predict_payload, img, str(XRAY_MODEL_FILE))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=f"X-ray engine unavailable (missing dependency): {exc}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")


@app.post("/admin/init-db", tags=["Administration"])
def reinitialize_database(force: bool = False):
    """Forces re-ingestion of the healthcare CSV dataset into SQLite."""
    try:
        result = init_db(force=force)
        return {"success": True, "result": result}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ==========================================
# CLI Execution
# ==========================================

def run_cli():
    parser = argparse.ArgumentParser(description="Healthcare Operations Copilot CLI & Server")
    parser.add_argument("--host", default=os.environ.get("API_HOST", "127.0.0.1"), help="FastAPI host binding (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("API_PORT", 8000)), help="FastAPI port (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable live code reloading")
    parser.add_argument("--init-db", action="store_true", help="Initialize the database and exit")

    args = parser.parse_args()

    if args.init_db:
        print("[*] Initializing database from CSV...")
        res = init_db(force=True)
        print(f"[✓] Database ready: {res}")
        sys.exit(0)

    print(f"\n=======================================================")
    print(f"  🏥 Healthcare Operations Copilot - FastAPI Server    ")
    print(f"  API Docs : http://{args.host}:{args.port}/docs        ")
    print(f"  Health   : http://{args.host}:{args.port}/health      ")
    print(f"=======================================================\n")
    uvicorn.run("main:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    run_cli()
