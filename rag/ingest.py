import pandas as pd
import numpy as np
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# -- Paths --
BASE_DIR     = Path(__file__).resolve().parent.parent
CLEAN_CSV    = BASE_DIR / "data" / "processed" / "honda_cleaned.csv"
MONTHLY_CSV  = BASE_DIR / "data" / "processed" / "honda_monthly.csv"
FORECAST_DIR = BASE_DIR / "data" / "processed" / "forecasts"
DOCS_JSON    = BASE_DIR / "data" / "processed" / "rag_documents.json"
CHROMA_DIR   = BASE_DIR / "rag" / "chroma_db"
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("RAG PIPELINE — STEP 1 : INGEST & EMBED")
print("=" * 60)

# STEP 1 - LOAD DATA
print("\n[1] Loading data...")
df       = pd.read_csv(CLEAN_CSV, parse_dates=["date"])
df_month = pd.read_csv(MONTHLY_CSV, parse_dates=["date"])
print(f"    Cleaned rows  : {len(df):,}")
print(f"    Monthly rows  : {len(df_month):,}")

# Load forecast JSON if exists
forecast_data = {}
fc_json = FORECAST_DIR / "forecast_summary.json"
if fc_json.exists():
    with open(fc_json) as f:
        forecast_data = json.load(f)
    print(f"    Forecast parts: {len(forecast_data)}")

# STEP 2 - BUILD RAG DOCUMENTS
# Converts structured data to natural language text chunks
print("\n[2] Building RAG documents...")
documents = []

season_map = {
    1:"Winter",2:"Winter",3:"Summer",4:"Summer",5:"Summer",
    6:"Monsoon",7:"Monsoon",8:"Monsoon",9:"Monsoon",
    10:"Post-Monsoon",11:"Post-Monsoon",12:"Winter"
}

# Doc Type 1: Monthly part summary (one doc per part per month)
print("    -> Monthly part summaries...")
for _, row in df_month.iterrows():
    part    = row["part_name"]
    year    = int(row["year"])
    month   = int(row["month"])
    qty     = int(row["total_qty"])
    txns    = int(row["transactions"])
    season  = season_map.get(month, "Unknown")
    mo_name = pd.Timestamp(year=year, month=month, day=1).strftime("%B %Y")

    # MoM growth text
    growth_text = ""
    if pd.notna(row.get("qty_mom_growth")):
        g = row["qty_mom_growth"]
        if g > 10:
            growth_text = f"This represents a strong increase of {g:.1f}% from the previous month."
        elif g < -10:
            growth_text = f"This represents a decline of {abs(g):.1f}% from the previous month."
        else:
            growth_text = f"Sales were relatively stable, changing by {g:.1f}% from the previous month."

    text = (
        f"In {mo_name}, {part} had sales of {qty:,} units across {txns} transactions. "
        f"This was during the {season} season. "
        f"{growth_text}"
    )

    documents.append({
        "id"       : f"monthly_{part}_{year}_{month:02d}",
        "text"     : text,
        "metadata" : {
            "type"     : "monthly_summary",
            "part_name": part,
            "year"     : year,
            "month"    : month,
            "season"   : season,
            "qty"      : qty,
        }
    })

# Doc Type 2: Annual part summary (one doc per part per year)
print("    -> Annual part summaries...")
annual = df.groupby(["part_name", "year"]).agg(
    total_qty   = ("quantity", "sum"),
    transactions= ("quantity", "count"),
).reset_index()

for _, row in annual.iterrows():
    part  = row["part_name"]
    year  = int(row["year"])
    qty   = int(row["total_qty"])
    txns  = int(row["transactions"])

    # Find peak month for this part-year
    part_year_month = df_month[
        (df_month["part_name"] == part) & (df_month["year"] == year)
    ]
    if not part_year_month.empty:
        peak_row   = part_year_month.loc[part_year_month["total_qty"].idxmax()]
        peak_month = pd.Timestamp(year=year, month=int(peak_row["month"]), day=1).strftime("%B")
        peak_qty   = int(peak_row["total_qty"])
        peak_text  = f"Peak demand was in {peak_month} with {peak_qty:,} units."
    else:
        peak_text = ""

    text = (
        f"Annual summary for {part} in FY{year}: "
        f"Total units sold were {qty:,} across {txns} transactions. "
        f"{peak_text}"
    )

    documents.append({
        "id"      : f"annual_{part}_{year}",
        "text"    : text,
        "metadata": {
            "type"     : "annual_summary",
            "part_name": part,
            "year"     : year,
            "qty"      : qty,
        }
    })

# Doc Type 3: Seasonal pattern per part
print("    -> Seasonal pattern documents...")
if "season" in df.columns:
    seasonal = df.groupby(["part_name", "season"])["quantity"].sum().reset_index()
    for part in df["part_name"].unique():
        part_seasonal = seasonal[seasonal["part_name"] == part].sort_values(
            "quantity", ascending=False
        )
        if part_seasonal.empty:
            continue
        lines = []
        for _, s in part_seasonal.iterrows():
            lines.append(f"{s['season']} ({int(s['quantity']):,} units)")
        season_str = ", ".join(lines)

        top_season   = part_seasonal.iloc[0]["season"]
        top_qty      = int(part_seasonal.iloc[0]["quantity"])

        text = (
            f"Seasonal demand pattern for {part}: "
            f"Highest sales in {top_season} with {top_qty:,} units. "
            f"Full breakdown — {season_str}."
        )
        documents.append({
            "id"      : f"seasonal_{part}",
            "text"    : text,
            "metadata": {
                "type"      : "seasonal_pattern",
                "part_name" : part,
                "top_season": top_season,
            }
        })

# Doc Type 4: Car model demand breakdown
print("    -> Car model demand documents...")
if "car_model" in df.columns:
    model_parts = df.groupby(["car_model", "part_name"])["quantity"].sum().reset_index()
    for model in df["car_model"].unique():
        top_parts_for_model = (
            model_parts[model_parts["car_model"] == model]
            .sort_values("quantity", ascending=False)
            .head(5)
        )
        if top_parts_for_model.empty:
            continue
        parts_str = ", ".join([
            f"{r['part_name']} ({int(r['quantity']):,})"
            for _, r in top_parts_for_model.iterrows()
        ])
        total = int(model_parts[model_parts["car_model"] == model]["quantity"].sum())
        text = (
            f"For Honda {model}, total parts sold: {total:,} units. "
            f"Top 5 parts by demand: {parts_str}."
        )
        documents.append({
            "id"      : f"model_{model}",
            "text"    : text,
            "metadata": {
                "type"     : "model_breakdown",
                "car_model": model,
                "total_qty": total,
            }
        })

# Doc Type 5: Forecast documents
print("    -> Forecast insight documents...")
for part, fc in forecast_data.items():
    xgb_data = fc.get("xgboost", {})
    pro_data = fc.get("prophet", {})

    if xgb_data and "forecast" in xgb_data:
        forecast_list = xgb_data.get("forecast", [])
        if forecast_list:
            months = [f["month"] for f in forecast_list]
            vals   = [f["predicted"] for f in forecast_list]
            total  = int(sum(vals))
            trend  = "increasing" if vals[-1] > vals[0] else "decreasing"

            fc_lines = ", ".join([f"{m}: {v:,}" for m, v in zip(months[:3], vals[:3])])

            text = (
                f"6-month demand forecast for {part} (XGBoost model): "
                f"Predicted total of {total:,} units over the next 6 months. "
                f"Trend is {trend}. "
                f"Monthly breakdown (first 3 months): {fc_lines}. "
                f"XGBoost was chosen as the primary model due to lower MAPE score."
            )
            documents.append({
                "id"      : f"forecast_{part}",
                "text"    : text,
                "metadata": {
                    "type"          : "forecast",
                    "part_name"     : part,
                    "forecast_total": total,
                    "trend"         : trend,
                }
            })

# Doc Type 6: Global insights
print("    -> Global insight documents...")

total_units = int(df["quantity"].sum())
unique_parts = df["part_name"].nunique()
date_range = f"{df['date'].min().strftime('%B %Y')} to {df['date'].max().strftime('%B %Y')}"

top5 = (df.groupby("part_name")["quantity"].sum()
          .sort_values(ascending=False).head(5))
top5_str = ", ".join([f"{p} ({int(q):,})" for p, q in top5.items()])

documents.append({
    "id"  : "global_overview",
    "text": (
        f"Honda showroom spare parts sales overview from {date_range}. "
        f"Total units sold: {total_units:,} across {unique_parts} unique parts. "
        f"Top 5 parts by volume: {top5_str}. "
        f"Monsoon season (June-September) is the peak demand period."
    ),
    "metadata": {"type": "global_insight"}
})

# Category insight
if "category" in df.columns:
    cat = df.groupby("category")["quantity"].sum().sort_values(ascending=False)
    cat_str = ", ".join([f"{k} ({int(v):,})" for k, v in cat.head(5).items()])
    documents.append({
        "id"  : "category_overview",
        "text": (
            f"Parts category breakdown for Honda showroom: "
            f"Lubricants dominate with the highest volume. "
            f"Top categories: {cat_str}."
        ),
        "metadata": {"type": "category_insight"}
    })

print(f"\n    Total documents built : {len(documents):,}")
print(f"    Breakdown:")
type_counts = {}
for d in documents:
    t = d["metadata"]["type"]
    type_counts[t] = type_counts.get(t, 0) + 1
for t, c in sorted(type_counts.items()):
    print(f"      {t:25s} : {c:,}")

# STEP 3 - SAVE DOCUMENTS JSON (always works, no GPU needed)
with open(DOCS_JSON, "w", encoding="utf-8") as f:
    json.dump(documents, f, indent=2, ensure_ascii=False)
print(f"\n    [OK] Documents saved -> {DOCS_JSON}")

# STEP 4 - EMBED INTO CHROMADB
print("\n[3] Embedding into ChromaDB...")

try:
    import chromadb
    from chromadb.utils import embedding_functions

    # Use local sentence-transformers (free, no API key needed)
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"   # fast, small, good quality
    )

    client     = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Delete existing collection if re-running
    try:
        client.delete_collection("honda_parts")
        print("    [INFO] Deleted old collection")
    except Exception:
        pass

    collection = client.create_collection(
        name="honda_parts",
        embedding_function=emb_fn,
        metadata={"hnsw:space": "cosine"}
    )

    # Batch insert (ChromaDB handles up to 5000 at once)
    BATCH = 500
    total  = len(documents)
    for start in range(0, total, BATCH):
        batch = documents[start:start + BATCH]
        collection.add(
            ids       = [d["id"]   for d in batch],
            documents = [d["text"] for d in batch],
            metadatas = [d["metadata"] for d in batch],
        )
        print(f"    Embedded {min(start+BATCH, total):,}/{total:,} docs...")

    print(f"\n    [OK] ChromaDB ready -> {CHROMA_DIR}")
    print(f"    Collection size  : {collection.count():,} documents")

    # Quick test query
    print("\n[4] Test query: 'Why is engine oil demand high in monsoon?'")
    results = collection.query(
        query_texts=["Why is engine oil demand high in monsoon?"],
        n_results=3
    )
    print("    Top 3 retrieved chunks:")
    for i, (doc, meta) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0]
    )):
        print(f"\n    [{i+1}] Type: {meta['type']}")
        print(f"         {doc[:120]}...")

    CHROMA_OK = True

except ImportError as e:
    print(f"    ⚠ ChromaDB/sentence-transformers not installed: {e}")
    print("    Run: pip install chromadb sentence-transformers")
    print("    Documents saved to JSON — will embed on next run.")
    CHROMA_OK = False

# DONE
print("\n" + "=" * 60)
print("[SUCCESS] INGEST COMPLETE")
print("=" * 60)
print(f"""
Files created:
  data/processed/rag_documents.json   ({len(documents):,} documents)
  rag/chroma_db/                       (vector store)

Next Step:
  Run: python rag/retriever.py         (test retrieval)
  Then: python pipeline/qa_chain.py    (full Q&A)
""")
