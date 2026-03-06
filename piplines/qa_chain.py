"""
Honda RAG Q&A Chain — Groq (Free Llama3)
Run : python pipeline/qa_chain.py
"""

import json
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# ── Load .env ─────────────────────────────────────────────────
BASE_DIR     = Path(__file__).resolve().parent.parent
FORECAST_DIR = BASE_DIR / "data" / "processed" / "forecasts"
METRICS_JSON = BASE_DIR / "data" / "processed" / "model_metrics.json"

def load_env():
    env_file = BASE_DIR / ".env"
    if env_file.exists():
        with open(env_file) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ[k.strip()] = v.strip().strip('"').strip("'")

load_env()

# ── Loaders ───────────────────────────────────────────────────
def load_forecasts() -> dict:
    fc_json = FORECAST_DIR / "forecast_summary.json"
    return json.load(open(fc_json)) if fc_json.exists() else {}

def load_metrics() -> dict:
    return json.load(open(METRICS_JSON)) if METRICS_JSON.exists() else {}

# ── RAG Retriever ─────────────────────────────────────────────
def retrieve_context(question: str, k: int = 5) -> str:
    try:
        sys.path.insert(0, str(BASE_DIR))
        from rag.retriever import retrieve
        docs = retrieve(question, k=k)
        return "\n\n".join([f"• {d['text']}" for d in docs])
    except Exception as e:
        return f"[Retrieval error: {e}]"

# ── Forecast Context ──────────────────────────────────────────
def safe_val(v):
    return int(sum(v)) if isinstance(v, list) else int(v)

def get_forecast_context(question: str, forecasts: dict) -> str:
    q = question.lower()
    lines = []
    for part, fc in forecasts.items():
        if any(w in q for w in part.lower().split()[:2]):
            xgb = fc.get("xgboost", {})
            if xgb:
                try:
                    s = ", ".join([f"{m}: {safe_val(v):,}" for m, v in list(xgb.items())[:3]])
                    lines.append(f"XGBoost forecast for {part}: {s}")
                except Exception:
                    pass
            pro = fc.get("prophet", {})
            if pro:
                try:
                    s = ", ".join([f"{m}: {safe_val(v):,}" for m, v in list(pro.items())[:3]])
                    lines.append(f"Prophet forecast for {part}: {s}")
                except Exception:
                    pass
    if not lines:
        for part, fc in list(forecasts.items())[:3]:
            xgb = fc.get("xgboost", {})
            if xgb:
                try:
                    lines.append(f"{part}: {sum(safe_val(v) for v in xgb.values()):,} units (6-month total)")
                except Exception:
                    pass
    return "\n".join(lines) or "No forecast data found."

# ── Groq LLM Call ─────────────────────────────────────────────
def call_groq(prompt: str) -> str:
    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        return (
            "[ERROR] GROQ_API_KEY not set.\n"
            "1. Go to console.groq.com -> sign up free\n"
            "2. Click API Keys -> Create Key\n"
            "3. Add to .env:  GROQ_API_KEY=gsk_xxxx"
        )
    try:
        from groq import Groq
        client = Groq(api_key=api_key)
        resp   = client.chat.completions.create(
            model      = "llama-3.3-70b-versatile",
            messages   = [{"role": "user", "content": prompt}],
            max_tokens = 1024,
            temperature= 0.3,
        )
        return resp.choices[0].message.content
    except ImportError:
        return "[ERROR] Groq not installed. Run: pip install groq"
    except Exception as e:
        return f"[Groq Error] {e}"

# ── Main ask() ────────────────────────────────────────────────
def ask(question: str, verbose: bool = True) -> str:
    context    = retrieve_context(question, k=5)
    fc_context = get_forecast_context(question, load_forecasts())
    xgb_metrics = load_metrics().get("xgboost", {})
    metrics_str = "\n".join(
        [f"{p}: MAPE={m['mape']}%" for p, m in list(xgb_metrics.items())[:3]]
    ) or "Metrics not available."

    if verbose:
        print(f"\n{'─'*55}")
        print(f"Q: {question}")
        print(f"{'─'*55}")
        print("[Retrieval] Found context chunks...")
        print("[Forecast]  Matched forecast data...")

    prompt = f"""You are a senior spare parts demand analyst for a Honda showroom.
Use ONLY the data provided below. Be concise and practical

=== HISTORICAL SALES CONTEXT (retrieved from ChromaDB) ===
{context}

=== DEMAND FORECASTS (XGBoost + Prophet, next 6 months) ===
{fc_context}

=== MODEL ACCURACY ===
{metrics_str}

=== QUESTION ===
{question}

=== INSTRUCTIONS ===
- Answer in 3-4 clear paragraphs
- Always cite specific numbers from the context above
- Mention seasonal patterns where relevant (monsoon, summer, winter)
- If a forecast is available, include it with confidence
- Mention which ML model was used and its MAPE accuracy
- End with a practical stock recommendation for the showroom manager
"""

    answer = call_groq(prompt)

    if verbose:
        print(f"\n{answer}\n")

    return answer

# ── Demo ──────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("HONDA RAG Q&A  —  Groq Llama3 70B (Free)")
    print("=" * 60)

    questions = [
        "Why is engine oil diesel demand increasing?",
        "Which parts should we stock more during monsoon season?",
        "What is the 6-month forecast for R-134A AC gas?",
    ]

    for q in questions:
        ask(q)
        print("─" * 55)

    print("\nDone! Next: streamlit run app/streamlit_app.py")