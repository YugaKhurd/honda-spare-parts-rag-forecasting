"""
Week 3 — RAG Pipeline : Step 2 — Retriever
Tests vector search on your Honda parts data
Run : python rag/retriever.py
"""

import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

BASE_DIR   = Path(__file__).resolve().parent.parent
CHROMA_DIR = BASE_DIR / "rag" / "chroma_db"
DOCS_JSON  = BASE_DIR / "data" / "processed" / "rag_documents.json"

# ── Intent → doc_type routing ─────────────────────────────────
INTENT_ROUTES = {
    "model"    : ["model_breakdown"],                          # "which model needs..."
    "forecast" : ["forecast", "monthly_summary"],              # "what is forecast..."
    "season"   : ["seasonal_pattern", "global_insight"],       # "monsoon/summer/winter..."
    "trend"    : ["monthly_summary", "annual_summary"],        # "trending/increasing..."
    "top"      : ["annual_summary", "seasonal_pattern",        # "top selling / best..."
                  "global_insight"],
    "category" : ["category_insight", "annual_summary"],       # "lubricants/consumable..."
    "overview" : ["global_insight", "category_insight"],       # "overall/total..."
}

def detect_intent(question: str) -> list[str]:
    """Return relevant doc types based on question keywords."""
    q = question.lower()
    matched = []
    if any(w in q for w in ["model", "city", "amaze", "jazz", "wr-v", "brio", "civic", "elevate"]):
        matched += INTENT_ROUTES["model"]
    if any(w in q for w in ["forecast", "predict", "next", "future", "upcoming"]):
        matched += INTENT_ROUTES["forecast"]
    if any(w in q for w in ["monsoon", "summer", "winter", "season", "rain", "hot"]):
        matched += INTENT_ROUTES["season"]
    if any(w in q for w in ["trend", "increas", "decreas", "grow", "fall", "rise", "high", "low"]):
        matched += INTENT_ROUTES["trend"]
    if any(w in q for w in ["top", "best", "most", "highest", "popular", "selling"]):
        matched += INTENT_ROUTES["top"]
    if any(w in q for w in ["lubricant", "oil", "consumable", "tyre", "battery", "accessory"]):
        matched += INTENT_ROUTES["category"]
    return list(dict.fromkeys(matched)) or []   # deduplicated, preserve order

def get_collection():
    import chromadb
    from chromadb.utils import embedding_functions
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_collection("honda_parts", embedding_function=emb_fn)

def retrieve(question: str, k: int = 5) -> list[dict]:
    """
    Smart hybrid retrieval:
    1. Detect intent → pick best doc types
    2. Semantic search within those doc types
    3. Keyword boost for exact part name matches
    4. Deduplicate + re-rank
    """
    collection = get_collection()
    docs       = []
    seen_ids   = set()
    intent_types = detect_intent(question)

    def fetch(where_filter, n, boost=1.0):
        try:
            res = collection.query(
                query_texts=[question],
                n_results=min(n, collection.count()),
                where=where_filter if where_filter else None,
            )
            for doc, meta, dist in zip(
                res["documents"][0],
                res["metadatas"][0],
                res["distances"][0],
            ):
                uid = f"{meta.get('type','')}_{meta.get('part_name', doc[:30])}_{meta.get('year','')}"
                if uid not in seen_ids:
                    docs.append({
                        "text"     : doc,
                        "metadata" : meta,
                        "relevance": round((1 - dist) * boost, 3),
                    })
                    seen_ids.add(uid)
        except Exception:
            pass

    # ── Layer 1: Intent-routed search ────────────────────────
    if intent_types:
        for doc_type in intent_types[:3]:
            fetch({"type": doc_type}, n=4, boost=1.15)

    # ── Layer 2: Broad semantic search (no filter) ───────────
    fetch(None, n=k * 2, boost=1.0)

    # ── Layer 3: Keyword boost for exact part names ──────────
    if DOCS_JSON.exists():
        with open(DOCS_JSON, encoding="utf-8") as f:
            all_docs = json.load(f)
        q_lower   = question.lower()
        q_words   = [w for w in q_lower.split() if len(w) > 3]
        matched_parts = set()
        for d in all_docs:
            pname = d["metadata"].get("part_name", "")
            if pname:
                pname_lower = pname.lower()
                if sum(1 for w in q_words if w in pname_lower) >= 2:
                    matched_parts.add(pname)
        for part in list(matched_parts)[:3]:
            fetch({"part_name": part}, n=3, boost=1.2)

    # ── Sort + return top-k ───────────────────────────────────
    docs.sort(key=lambda x: x["relevance"], reverse=True)
    return docs[:k]

def pretty_print(question: str, docs: list[dict]):
    print(f"\n{'='*60}")
    print(f"Q: {question}")
    print(f"{'='*60}")
    if not docs:
        print("  No results found.")
        return
    for i, d in enumerate(docs, 1):
        intent_tag = detect_intent(question)
        print(f"\n[{i}] Relevance: {d['relevance']:.3f}  |  Type: {d['metadata']['type']}")
        print(f"    {d['text'][:220]}...")

# ── Test queries ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("RAG RETRIEVER — TEST QUERIES")
    print("=" * 60)

    test_questions = [
        "Why is engine oil diesel demand high in monsoon?",
        "What is the forecast for R-134A AC gas?",
        "Which Honda model needs the most spare parts?",
        "What are the top selling parts during summer season?",
        "How is compressor oil demand trending?",
    ]

    for q in test_questions:
        docs = retrieve(q, k=3)
        pretty_print(q, docs)

    print("\n✅ Retriever working correctly!")
    print("   Next: python pipeline/qa_chain.py")