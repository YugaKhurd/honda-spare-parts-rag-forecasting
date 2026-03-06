# 🚗 Honda Spare Parts — RAG Forecasting System

> An end-to-end AI system combining **Time Series Forecasting** + **RAG (Retrieval-Augmented Generation)** on 4 years of Honda showroom spare parts sales data.

---

## 📌 Project Overview

This project answers business questions like:
- *"Why is engine oil diesel demand increasing?"*
- *"Which parts should we stock before monsoon season?"*
- *"What is the 6-month forecast for R-134A AC gas?"*

Using a pipeline of:
1. **XGBoost + Prophet** forecasting models
2. **ChromaDB** vector database with 34,585 embedded documents
3. **Groq Llama3 70B** LLM for natural language explanations
4. **Streamlit** dashboard for interactive Q&A and visualizations

---

## 📊 Dataset

| Property | Value |
|----------|-------|
| Source | Honda car showroom (India) |
| Period | April 2020 – March 2024 |
| Records | 161,381 transactions |
| Unique Parts | 2,913 |
| Car Models | 29 (Amaze, City, WR-V, Jazz, etc.) |
| Top Category | Lubricants (42% of volume) |

---

## 🏗️ Architecture

```
Excel Data (4 years)
       │
       ▼
┌─────────────────┐     ┌──────────────────────┐
│   EDA + Clean   │     │   Time Series Models  │
│  eda_honda.py   │────▶│  XGBoost  │  Prophet  │
└─────────────────┘     │  MAPE: 6.5%│  MAPE:26% │
                        └──────────────────────┘
                                   │
                                   ▼
                        ┌──────────────────────┐
                        │    RAG Pipeline       │
                        │  34,585 documents     │
                        │  ChromaDB + MiniLM    │
                        │  Hybrid Retrieval     │
                        └──────────────────────┘
                                   │
                                   ▼
                        ┌──────────────────────┐
                        │   Groq Llama3 70B     │
                        │  Grounded Answers     │
                        │  with Real Numbers    │
                        └──────────────────────┘
                                   │
                                   ▼
                        ┌──────────────────────┐
                        │  Streamlit Dashboard  │
                        │  Ask AI  │  Charts    │
                        │  Forecasts│  Models   │
                        └──────────────────────┘
```

---

## 📁 Folder Structure

```
honda-rag-forecasting/
│
├── data/
│   ├── raw/                          ← Original Excel file (not on GitHub)
│   └── processed/                    ← Cleaned CSVs + forecast JSON
│       ├── honda_cleaned.csv
│       ├── honda_monthly.csv
│       └── forecasts/
│           └── forecast_summary.json
│
├── outputs/
│   ├── eda_charts/                   ← EDA visualizations (8 charts)
│   └── forecast_charts/              ← Forecast charts
│
├── forecasting/
│   └── train_models.py               ← Prophet + XGBoost training
│
├── rag/
│   ├── ingest.py                     ← Build + embed 34,585 documents
│   ├── retriever.py                  ← Hybrid retrieval (intent + semantic)
│   └── chroma_db/                    ← Vector store (not on GitHub)
│
├── piplines/
│   └── qa_chain.py                   ← RAG + Groq Q&A chain
│
├── app/
│   └── streamlit_app.py              ← Dashboard UI
│
├── eda_honda.py                      ← EDA + cleaning + feature engineering
├── requirements.txt
├── .env                              ← API keys (not on GitHub)
├── .gitignore
└── README.md
```

---

## 🚀 Setup & Run

### 1. Clone & Install

```bash
git clone https://github.com/yourusername/honda-rag-forecasting.git
cd honda-rag-forecasting
pip install -r requirements.txt
```

### 2. Add your data
Place your Excel file in:
```
data/raw/SALE 1 APRIL-2020 TO 31 MARCH-2024.xlsx
```

### 3. Set API Key
Create a `.env` file in the root:
```
GROQ_API_KEY=gsk_your_key_here
```
Get a free key at **console.groq.com** (no credit card needed)

### 4. Run pipeline in order

```bash
# Week 1 — EDA & Cleaning
python eda_honda.py

# Week 2 — Train Forecasting Models
python forecasting/train_models.py

# Week 3 — Build RAG Vector Store
python rag/ingest.py

# Test Q&A in terminal
python piplines/qa_chain.py

# Week 4 — Launch Dashboard
streamlit run app/streamlit_app.py
```

---

## 📈 Model Results

| Part | XGBoost MAPE | Prophet MAPE |
|------|-------------|--------------|
| Engine Oil - Diesel | **6.5%** | 26.0% |
| Engine Oil Synthetic Petrol | **17.1%** | 53.5% |
| R-134A AC Gas | **16.1%** | 36.9% |
| Oil Filter | **7.9%** | 30.8% |
| Compressor Oil | **14.2%** | 37.3% |

> XGBoost outperforms Prophet on all parts due to strong lag patterns from predictable service intervals.

---

## 🗄️ RAG Document Types

| Type | Count | Description |
|------|-------|-------------|
| monthly_summary | 24,304 | Part sales per month with MoM growth |
| annual_summary | 7,332 | Yearly totals with peak month |
| seasonal_pattern | 2,913 | Monsoon/Summer/Winter breakdown per part |
| model_breakdown | 29 | Top parts per Honda car model |
| forecast | 5 | 6-month XGBoost + Prophet predictions |
| global_insight | 2 | Overall dataset summaries |
| **Total** | **34,585** | |

---

## 💬 Sample Q&A Output

**Q: Why is engine oil diesel demand high in monsoon?**

> Engine Oil - Diesel (100Ml) shows its highest seasonal demand during Monsoon with **106,511 units** — nearly double Summer demand (53,984 units). In September 2020 alone, sales reached 7,553 units with a **20.6% MoM increase**. This pattern is driven by the Amaze Diesel fleet (256,995 units annually — the #1 model) requiring oil changes after heavy monsoon driving conditions...

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Data Processing | Pandas, NumPy |
| Forecasting | Prophet, XGBoost, Scikit-learn |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector DB | ChromaDB |
| LLM | Groq Llama3 70B (free) |
| Dashboard | Streamlit + Plotly |
| Environment | Python 3.12, Anaconda |

---

## 📄 License

MIT License — free to use and modify.

---

*Built as a portfolio project demonstrating RAG + Time Series Forecasting on real automotive retail data.*