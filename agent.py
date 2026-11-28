"""
AI Healthcare Operations Copilot Agent
Integrates Google Gemini with LangChain tool-calling, strict SQL safety validation,
and structured multi-step execution tracking.
"""

import os
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from dotenv import load_dotenv

# Load local environment variables from .env
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env")

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from database import (
    DB_PATH,
    TABLE_NAME,
    get_schema_text,
    execute_safe_query,
    sanitize_and_validate_sql,
    detect_outliers as db_detect_outliers,
)


# Model IDs are configurable via the GEMINI_MODEL env var. "gemini-3.1-flash-lite" is the
# fast/cheap default; "gemini-3.5-flash" is the stronger option.
DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")
FALLBACK_MODEL = "gemini-3.1-flash-lite"
AVAILABLE_MODELS = ["gemini-3.1-flash-lite", "gemini-3.5-flash"]


@tool
def run_sql(query: str) -> str:
    """
    Executes a validated read-only SELECT SQL query against the healthcare database (ops_copilot.db).
    Returns columns, row count, and up to 50 preview rows formatted as JSON.
    """
    result = execute_safe_query(query, max_rows=50)
    if not result["success"]:
        return json.dumps({"error": result["error"], "sql": query})

    return json.dumps(
        {
            "row_count": result["row_count"],
            "truncated": result["truncated"],
            "columns": result["columns"],
            "rows": result["rows"],
            "sql": result.get("sql", query),
        }
    )


# Backward-compatible wrapper for existing scripts
def detect_numeric_outliers(
    metric_col: str = "Billing Amount",
    method: str = "iqr",
    iqr_multiplier: float = 1.5,
    z_threshold: float = 3.0,
    top_n: int = 10,
    **kwargs,
):
    """Backward-compatible helper returning a DataFrame of flagged outliers."""
    import pandas as pd
    res = db_detect_outliers(
        metric_col=metric_col,
        method=method,
        iqr_multiplier=iqr_multiplier,
        z_threshold=z_threshold,
        top_n=top_n,
    )
    return pd.DataFrame(res["outliers"])


def run_heuristic_fallback(question: str) -> Optional[Dict[str, Any]]:
    """
    Provides deterministic SQL answers for standard queries when an LLM API key
    is not yet configured or when offline testing is desired.
    """
    q_lower = question.lower()
    sql = None

    if "diabetes" in q_lower and ("billing" in q_lower or "average" in q_lower or "cost" in q_lower):
        sql = (
            'SELECT AVG("Billing Amount") as avg_billing, '
            'COUNT(*) as patient_count '
            f'FROM "{TABLE_NAME}" WHERE "Medical Condition_Diabetes" = 1'
        )
    elif "hypertension" in q_lower and ("billing" in q_lower or "cost" in q_lower):
        sql = (
            'SELECT AVG("Billing Amount") as avg_billing, '
            'COUNT(*) as patient_count '
            f'FROM "{TABLE_NAME}" WHERE "Medical Condition_Hypertension" = 1'
        )
    elif "average billing" in q_lower or "avg billing" in q_lower:
        sql = f'SELECT AVG("Billing Amount") as avg_billing, MIN("Billing Amount") as min_billing, MAX("Billing Amount") as max_billing FROM "{TABLE_NAME}"'
    elif "length of stay" in q_lower and ("top" in q_lower or "room" in q_lower or "highest" in q_lower):
        sql = (
            'SELECT "Room Number", AVG("Length of Stay") as avg_stay, COUNT(*) as admissions '
            f'FROM "{TABLE_NAME}" GROUP BY "Room Number" ORDER BY avg_stay DESC LIMIT 5'
        )
    elif "daily cost" in q_lower or ("cost per day" in q_lower and "admission" in q_lower):
        sql = (
            'SELECT CASE WHEN "Admission Type_Emergency" = 1 THEN \'Emergency\' '
            'WHEN "Admission Type_Elective" = 1 THEN \'Elective\' ELSE \'Urgent\' END AS admission_type, '
            'ROUND(AVG("Cost per Day"), 2) AS avg_daily_cost, COUNT(*) AS patients '
            f'FROM "{TABLE_NAME}" GROUP BY admission_type'
        )
    elif "age group" in q_lower and ("revenue" in q_lower or "count" in q_lower or "patients" in q_lower):
        sql = (
            "SELECT CASE WHEN Age < 18 THEN '0-17' WHEN Age <= 35 THEN '18-35' WHEN Age <= 55 THEN '36-55' "
            "WHEN Age <= 70 THEN '56-70' ELSE '71+' END AS age_bracket, "
            'ROUND(SUM("Billing Amount"), 2) AS total_revenue, COUNT(*) AS patient_count '
            f'FROM "{TABLE_NAME}" GROUP BY age_bracket ORDER BY MIN(Age)'
        )
    elif "how many" in q_lower or "total patients" in q_lower or "patient count" in q_lower:
        sql = f'SELECT COUNT(*) as total_patients FROM "{TABLE_NAME}"'

    if sql:
        result = execute_safe_query(sql)
        if result["success"]:
            answer_text = (
                f"Generated from heuristic engine: Based on the database, "
                f"the query returned {result['row_count']} row(s). "
                f"Data summary: {result['rows']}"
            )
            return {
                "question": question,
                "answer": answer_text,
                "sql_queries": [sql],
                "data": result["rows"],
                "columns": result["columns"],
                "steps": [
                    {
                        "step": 1,
                        "type": "heuristic_fallback",
                        "sql": sql,
                        "result_count": result["row_count"],
                    }
                ],
                "model": "heuristic-rule-engine",
                "success": True,
                "error": None,
            }
    return None


def extract_text_content(content: Any) -> str:
    """Safely extracts clean markdown string from LangChain content objects."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict) and "text" in p:
                parts.append(p["text"])
            elif isinstance(p, str):
                parts.append(p)
            else:
                parts.append(str(p))
        return "".join(parts).strip()
    return str(content).strip()


def execute_agent_query(
    question: str,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    max_steps: int = 5,
) -> Dict[str, Any]:
    """
    Executes a natural language query against the healthcare database using an
    LLM tool-calling agent with strict security boundaries, automatic 503 fallback,
    and full step transparency.
    """
    start_time = time.time()
    model_name = model_name or DEFAULT_MODEL
    effective_key = api_key or os.environ.get("GOOGLE_API_KEY")

    if not effective_key:
        fallback = run_heuristic_fallback(question)
        if fallback:
            fallback["execution_time_sec"] = round(time.time() - start_time, 3)
            return fallback

        return {
            "question": question,
            "answer": (
                "⚠️ GOOGLE_API_KEY is not configured on the server, and this question is not covered by "
                "the offline rule engine. Set GOOGLE_API_KEY in your .env file (local) or in the "
                "hosting dashboard's environment variables (Render)."
            ),
            "sql_queries": [],
            "data": [],
            "columns": [],
            "steps": [],
            "execution_time_sec": round(time.time() - start_time, 3),
            "model": model_name,
            "success": False,
            "error": "Missing GOOGLE_API_KEY",
        }

    try:
        os.environ["GOOGLE_API_KEY"] = effective_key
        schema_text = get_schema_text()

        # Prioritize responsive models (gemini-3.1-flash-lite is fastest and highly available)
        used_model = model_name
        llm = ChatGoogleGenerativeAI(
            model=used_model,
            google_api_key=effective_key,
            temperature=0.0,
            timeout=25.0,
            max_retries=2,
        )

        tools = [run_sql]
        llm_with_tools = llm.bind_tools(tools)
        tool_map = {"run_sql": run_sql}

        system_prompt = (
            "You are an expert Healthcare Operations Data Analyst and Clinical Assistant.\n"
            "You have access to a database of 54,860 patient records via the `run_sql` tool.\n\n"
            "GUIDELINES:\n"
            "1. When questions pertain to patient data, hospital billing, length of stay, or operational metrics, ALWAYS call `run_sql` to retrieve exact ground-truth records.\n"
            "2. Only write standard, read-only SELECT or WITH SQL statements.\n"
            "3. Enclose column names in double quotes when needed (e.g. SELECT AVG(\"Billing Amount\")).\n"
            "4. Binary indicator columns (such as \"Medical Condition_Diabetes\", \"Medical Condition_Cancer\") use 1 for True and 0 for False.\n"
            "5. If the user asks a general clinical or medical inquiry (such as what a disease or condition is), provide an empathetic, accurate medical overview, and also mention related metrics from our hospital dataset if relevant.\n"
            "6. Always provide clear, professional, executive responses with numbers, percentages, or actionable takeaways.\n\n"
            f"{schema_text}"
        )

        messages: List[Any] = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=question),
        ]

        steps: List[Dict[str, Any]] = []
        sql_queries: List[str] = []
        latest_data: List[Dict[str, Any]] = []
        latest_columns: List[str] = []

        for step_idx in range(1, max_steps + 1):
            try:
                ai_msg = llm_with_tools.invoke(messages)
            except Exception as invoke_err:
                err_str = str(invoke_err)
                # If the model is overloaded (503), auto-switch to the lite model
                if ("503" in err_str or "UNAVAILABLE" in err_str or "high demand" in err_str) and used_model != FALLBACK_MODEL:
                    used_model = FALLBACK_MODEL
                    fallback_llm = ChatGoogleGenerativeAI(
                        model=used_model,
                        google_api_key=effective_key,
                        temperature=0.0,
                        timeout=20.0,
                        max_retries=1,
                    )
                    llm_with_tools = fallback_llm.bind_tools(tools)
                    ai_msg = llm_with_tools.invoke(messages)
                else:
                    raise invoke_err

            messages.append(ai_msg)

            # If no tool calls, model has produced final response
            if not ai_msg.tool_calls:
                elapsed = round(time.time() - start_time, 3)
                answer_text = extract_text_content(ai_msg.content)
                return {
                    "question": question,
                    "answer": answer_text,
                    "sql_queries": sql_queries,
                    "data": latest_data,
                    "columns": latest_columns,
                    "steps": steps,
                    "execution_time_sec": elapsed,
                    "model": used_model,
                    "success": True,
                    "error": None,
                }

            # Execute tool calls
            for call in ai_msg.tool_calls:
                query_str = ""  # reset per call (previously leaked from earlier iterations)
                tool_fn = tool_map.get(call["name"])
                if tool_fn is None:
                    tool_output = json.dumps({"error": f"Unknown tool: {call['name']}"})
                else:
                    try:
                        args = call["args"]
                        if isinstance(args, str):
                            query_str = args
                        elif isinstance(args, dict):
                            query_str = args.get("query", "")
                        else:
                            query_str = str(args)

                        if query_str:
                            sql_queries.append(query_str)

                        raw_output = tool_fn.invoke(args)
                        tool_output = str(raw_output)

                        # Parse preview data if returned
                        try:
                            parsed_tool_data = json.loads(tool_output)
                            if isinstance(parsed_tool_data, dict):
                                if "rows" in parsed_tool_data and parsed_tool_data["rows"]:
                                    latest_data = parsed_tool_data["rows"]
                                if "columns" in parsed_tool_data:
                                    latest_columns = parsed_tool_data["columns"]
                        except Exception:
                            pass

                    except Exception as err:
                        tool_output = json.dumps({"error": f"Tool execution failed: {str(err)}"})

                step_record = {
                    "step": step_idx,
                    "tool": call["name"],
                    "query": query_str,
                    "raw_output": tool_output,
                }
                steps.append(step_record)

                messages.append(ToolMessage(content=tool_output, tool_call_id=call["id"]))

        elapsed = round(time.time() - start_time, 3)
        return {
            "question": question,
            "answer": "Reached maximum tool execution steps without completing the query.",
            "sql_queries": sql_queries,
            "data": latest_data,
            "columns": latest_columns,
            "steps": steps,
            "execution_time_sec": elapsed,
            "model": model_name,
            "success": False,
            "error": "Max tool steps exceeded",
        }

    except Exception as exc:
        elapsed = round(time.time() - start_time, 3)
        # Try fallback if available
        fallback = run_heuristic_fallback(question)
        if fallback:
            fallback["execution_time_sec"] = elapsed
            fallback["error"] = f"LLM error: {str(exc)}; resolved via fallback engine."
            return fallback

        return {
            "question": question,
            "answer": f"Agent encountered an execution error: {str(exc)}",
            "sql_queries": [],
            "data": [],
            "columns": [],
            "steps": [],
            "execution_time_sec": elapsed,
            "model": model_name,
            "success": False,
            "error": str(exc),
        }


# CLI test execution
if __name__ == "__main__":
    test_question = "What is the average Billing Amount for patients with diabetes?"
    print(f"Testing Question: {test_question}\n")
    response = execute_agent_query(test_question)
    print("Agent Response:")
    print(json.dumps(response, indent=2))

    print("\nVerifying outlier helper:")
    outliers = detect_numeric_outliers("Billing Amount", method="iqr", top_n=3)
    print(outliers)
