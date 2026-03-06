"""
EDA + Cleaning + Feature Engineering
Honda Spare Parts Sales Data (April 2020 - March 2024)
Run: python eda_honda.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
import os
from pathlib import Path

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG  — Windows-safe paths using pathlib
# ─────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent          # folder where eda_honda.py lives
RAW_DIR    = BASE_DIR / "data" / "raw"

# Auto-find the Excel file (handles any filename)
excel_files = list(RAW_DIR.glob("*.xlsx")) + list(RAW_DIR.glob("*.xls"))
if not excel_files:
    raise FileNotFoundError(f"No Excel file found in {RAW_DIR}\nPlease put your .xlsx file there.")
RAW_FILE = excel_files[0]
print(f"  Found file     : {RAW_FILE.name}")
CLEAN_CSV   = BASE_DIR / "data" / "processed" / "honda_cleaned.csv"
MONTHLY_CSV = BASE_DIR / "data" / "processed" / "honda_monthly.csv"
OUTPUT_DIR  = BASE_DIR / "outputs" / "eda_charts"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(BASE_DIR / "data" / "processed").mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# STEP 1 — LOAD DATA
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 1 : LOADING DATA")
print("="*60)

# Read all sheets; Honda files often have month-wise sheets
xl   = pd.ExcelFile(RAW_FILE)
sheets = xl.sheet_names
print(f"Sheets found  : {sheets}")

# ── Try to auto-detect the right sheet ──────
# If only one sheet, use it; otherwise merge all
dfs = []
for sheet in sheets:
    try:
        tmp = xl.parse(sheet)
        if tmp.shape[1] >= 3:          # must have at least 3 columns
            tmp["_sheet"] = sheet
            dfs.append(tmp)
            print(f"  ✓ {sheet:30s}  rows={tmp.shape[0]}  cols={tmp.shape[1]}")
    except Exception as e:
        print(f"  ✗ {sheet} — {e}")

df_raw = pd.concat(dfs, ignore_index=True)
print(f"\nCombined shape : {df_raw.shape}")
print("\nAll columns found:")
for c in df_raw.columns:
    print(f"   {c}")

# ─────────────────────────────────────────────
# STEP 2 — SMART COLUMN MAPPING
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 2 : COLUMN MAPPING")
print("="*60)

# Auto-detect columns by keyword matching (handles Hindi/English headers)
col_map   = {}
col_lower = {c: c.lower() for c in df_raw.columns}

def find_col(keywords):
    for col, low in col_lower.items():
        if any(k in low for k in keywords):
            return col
    return None

date_col     = find_col(["date", "dt", "closure", "invoice", "bill"])
part_code_col= find_col(["partcode", "part_code", "labor_part", "partno"])
desc_col     = find_col(["description", "desc"])          # ← actual part name
qty_col      = find_col(["qty", "quantity", "units", "sold", "qnty"])
price_col    = find_col(["price", "rate", "mrp"])
revenue_col  = find_col(["amount", "total", "value", "revenue", "net"])
category_col = find_col(["category", "cat", "group", "type", "part_type"])
model_col    = find_col(["model", "car", "vehicle"])
ro_col       = find_col(["ro_order", "ro order", "order"])

# ── Use Description as part_name (human readable) ───
# Labor_PartCode kept as part_code (useful for RAG lookup)
part_col = desc_col   # e.g. "Brake Pad Front", "Oil Filter"

print(f"  Date column     : {date_col}")
print(f"  Part code col   : {part_code_col}  (kept as 'part_code')")
print(f"  Part name col   : {part_col}        (Description → 'part_name')")
print(f"  Quantity column : {qty_col}")
print(f"  Price column    : {price_col}")
print(f"  Revenue column  : {revenue_col}")
print(f"  Category column : {category_col}")
print(f"  Model column    : {model_col}")
print(f"  RO Order col    : {ro_col}")

# ── Rename to standard names ─────────────────
rename = {}
if date_col:      rename[date_col]      = "date"
if part_col:      rename[part_col]      = "part_name"       # Description → part_name
if part_code_col: rename[part_code_col] = "part_code"       # Labor_PartCode → part_code
if qty_col:       rename[qty_col]       = "quantity"
if price_col:     rename[price_col]     = "unit_price"
if revenue_col:   rename[revenue_col]   = "revenue"
if category_col:  rename[category_col]  = "category"
if model_col:     rename[model_col]     = "car_model"
if ro_col:        rename[ro_col]        = "ro_order"

df = df_raw.rename(columns=rename).copy()
print(f"\nRenamed columns : {list(rename.values())}")

# ─────────────────────────────────────────────
# STEP 3 — CLEAN DATA
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 3 : CLEANING")
print("="*60)

before = len(df)

# 3a. Parse dates
if "date" in df.columns:
    df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)
    df.dropna(subset=["date"], inplace=True)
    print(f"  Date range     : {df['date'].min().date()}  →  {df['date'].max().date()}")

# 3b. Numeric columns
for col in ["quantity", "unit_price", "revenue"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# 3c. Drop rows where quantity or revenue is missing / zero / negative
for col in ["quantity", "revenue"]:
    if col in df.columns:
        df = df[df[col].notna() & (df[col] > 0)]

# 3d. Strip whitespace from text columns
for col in ["part_name", "part_code", "category", "car_model"]:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip().str.title()

# 3e. Show sample of part names so user can verify Description is correct
if "part_name" in df.columns:
    print(f"\n  Sample part names (from Description column):")
    for p in df["part_name"].dropna().unique()[:10]:
        print(f"    → {p}")

if "car_model" in df.columns:
    print(f"\n  Car models found : {sorted(df['car_model'].dropna().unique().tolist())}")

# 3e. Drop helper column
df.drop(columns=["_sheet"], errors="ignore", inplace=True)

# 3f. Duplicates
dup = df.duplicated().sum()
df.drop_duplicates(inplace=True)

after = len(df)
print(f"  Rows before    : {before}")
print(f"  Duplicates     : {dup}")
print(f"  Rows after     : {after}")
print(f"  Null summary :\n{df.isnull().sum().to_string()}")

# ─────────────────────────────────────────────
# STEP 4 — FEATURE ENGINEERING
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 4 : FEATURE ENGINEERING")
print("="*60)

if "date" in df.columns:
    df["year"]          = df["date"].dt.year
    df["month"]         = df["date"].dt.month
    df["month_name"]    = df["date"].dt.strftime("%b")
    df["quarter"]       = df["date"].dt.quarter
    df["week"]          = df["date"].dt.isocalendar().week.astype(int)
    df["day_of_week"]   = df["date"].dt.dayofweek       # 0=Mon
    df["is_weekend"]    = df["day_of_week"].isin([5, 6]).astype(int)
    df["year_month"]    = df["date"].dt.to_period("M")

    # Indian fiscal year  (April = start of FY)
    df["fiscal_year"]   = df["date"].apply(
        lambda d: f"FY{d.year}-{str(d.year+1)[-2:]}" if d.month >= 4
                  else f"FY{d.year-1}-{str(d.year)[-2:]}"
    )

    # Season (India-specific)
    season_map = {
        1: "Winter", 2: "Winter",  3: "Summer",
        4: "Summer", 5: "Summer",  6: "Monsoon",
        7: "Monsoon",8: "Monsoon", 9: "Monsoon",
       10: "Post-Monsoon",11:"Post-Monsoon",12:"Winter"
    }
    df["season"] = df["month"].map(season_map)

    print("  Date features  : year, month, quarter, week, season, fiscal_year")

# ── Revenue features ─────────────────────────
if "revenue" in df.columns and "quantity" in df.columns:
    if "unit_price" not in df.columns:
        df["unit_price"] = (df["revenue"] / df["quantity"]).round(2)
    print("  unit_price     : derived from revenue / quantity")

# ── Monthly part-level aggregation (for forecasting) ─────────
if all(c in df.columns for c in ["date", "part_name", "quantity"]):
    df_monthly = (
        df.groupby(["part_name", "year", "month"])
          .agg(
              total_qty     = ("quantity", "sum"),
              total_revenue = ("revenue",  "sum") if "revenue" in df.columns else ("quantity","count"),
              transactions  = ("quantity", "count"),
          )
          .reset_index()
    )
    df_monthly["date"] = pd.to_datetime(
        df_monthly[["year","month"]].assign(day=1)
    )

    # Lag features per part (1-month, 3-month, 12-month)
    df_monthly.sort_values(["part_name","date"], inplace=True)
    for lag in [1, 3, 12]:
        df_monthly[f"qty_lag_{lag}m"] = (
            df_monthly.groupby("part_name")["total_qty"].shift(lag)
        )

    # Rolling mean (3-month)
    df_monthly["qty_roll_3m"] = (
        df_monthly.groupby("part_name")["total_qty"]
                  .transform(lambda x: x.shift(1).rolling(3).mean())
    )

    # Month-over-month growth
    df_monthly["qty_mom_growth"] = (
        df_monthly.groupby("part_name")["total_qty"].pct_change() * 100
    ).round(2)

    df_monthly.to_csv(MONTHLY_CSV, index=False)
    print(f"  Monthly agg    : {df_monthly.shape}  → data/processed/honda_monthly.csv")

# ─────────────────────────────────────────────
# STEP 5 — SAVE CLEANED DATA
# ─────────────────────────────────────────────
df.to_csv(CLEAN_CSV, index=False)
print(f"\n  ✓ Cleaned data saved → {CLEAN_CSV}")

# ─────────────────────────────────────────────
# STEP 6 — EDA INSIGHTS
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 6 : EDA INSIGHTS")
print("="*60)

print(f"\n  Total Records      : {len(df):,}")
if "part_name" in df.columns:
    print(f"  Unique Parts       : {df['part_name'].nunique():,}")
if "date" in df.columns:
    print(f"  Date Range         : {df['date'].min().date()} → {df['date'].max().date()}")
if "revenue" in df.columns:
    print(f"  Total Revenue      : ₹{df['revenue'].sum():,.0f}")
    print(f"  Avg Order Value    : ₹{df['revenue'].mean():,.2f}")
if "quantity" in df.columns:
    print(f"  Total Units Sold   : {df['quantity'].sum():,.0f}")

if "part_name" in df.columns and "quantity" in df.columns:
    print("\n  Top 10 Parts by Quantity (using Description):")
    top10 = df.groupby("part_name")["quantity"].sum().sort_values(ascending=False).head(10)
    for p, v in top10.items():
        print(f"    {p:45s}  {v:>10,.0f} units")

if "car_model" in df.columns and "quantity" in df.columns:
    print("\n  Sales by Car Model:")
    m = df.groupby("car_model")["quantity"].sum().sort_values(ascending=False)
    for k, v in m.items():
        print(f"    {k:20s}  {v:>10,.0f} units")

if "category" in df.columns and "quantity" in df.columns:
    print("\n  Sales by Part Category (Part_Type):")
    c = df.groupby("category")["quantity"].sum().sort_values(ascending=False)
    for k, v in c.items():
        print(f"    {k:20s}  {v:>10,.0f} units")

if "season" in df.columns and "quantity" in df.columns:
    print("\n  Sales by Season:")
    s = df.groupby("season")["quantity"].sum().sort_values(ascending=False)
    for k, v in s.items():
        print(f"    {k:15s}  {v:>10,.0f} units")

# ─────────────────────────────────────────────
# STEP 7 — CHARTS
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 7 : GENERATING CHARTS")
print("="*60)

sns.set_theme(style="whitegrid", palette="muted")
SAVED = []

def save(name):
    path = OUTPUT_DIR / f"{name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    SAVED.append(str(path))
    print(f"  ✓ {path}")

# Chart 1 — Monthly revenue trend
if all(c in df.columns for c in ["date","revenue"]):
    monthly_rev = df.groupby(df["date"].dt.to_period("M"))["revenue"].sum()
    monthly_rev.index = monthly_rev.index.to_timestamp()
    fig, ax = plt.subplots(figsize=(14,4))
    ax.plot(monthly_rev.index, monthly_rev.values, marker="o", linewidth=2, color="#E63946")
    ax.fill_between(monthly_rev.index, monthly_rev.values, alpha=0.15, color="#E63946")
    ax.set_title("Monthly Revenue Trend (FY 2020–24)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Revenue (₹)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"₹{x/1e5:.1f}L"))
    plt.tight_layout()
    save("01_monthly_revenue_trend")

# Chart 2 — Top 15 parts by revenue
if all(c in df.columns for c in ["part_name","revenue"]):
    top15 = df.groupby("part_name")["revenue"].sum().sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(10,7))
    top15.plot(kind="barh", ax=ax, color="#457B9D")
    ax.set_title("Top 15 Parts by Total Revenue", fontsize=13, fontweight="bold")
    ax.set_xlabel("Revenue (₹)")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"₹{x/1e5:.1f}L"))
    plt.tight_layout()
    save("02_top15_parts_revenue")

# Chart 3 — Monthly quantity heatmap (year × month)
if all(c in df.columns for c in ["year","month","quantity"]):
    pivot = df.groupby(["year","month"])["quantity"].sum().unstack(fill_value=0)
    pivot.columns = ["Jan","Feb","Mar","Apr","May","Jun",
                     "Jul","Aug","Sep","Oct","Nov","Dec"][:len(pivot.columns)]
    fig, ax = plt.subplots(figsize=(13,4))
    sns.heatmap(pivot, annot=True, fmt=",", cmap="YlOrRd", ax=ax, linewidths=0.5)
    ax.set_title("Sales Quantity Heatmap (Year × Month)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save("03_quantity_heatmap")

# Chart 4 — Season-wise quantity
if "season" in df.columns and "quantity" in df.columns:
    season_order = ["Summer","Monsoon","Post-Monsoon","Winter"]
    s = df.groupby("season")["quantity"].sum().reindex(season_order).dropna()
    fig, ax = plt.subplots(figsize=(7,4))
    colors = ["#F4A261","#2A9D8F","#264653","#E9C46A"]
    s.plot(kind="bar", ax=ax, color=colors, edgecolor="white", rot=0)
    ax.set_title("Units Sold by Season", fontsize=13, fontweight="bold")
    ax.set_ylabel("Total Quantity")
    plt.tight_layout()
    save("04_season_sales")

# Chart 5 — Fiscal year comparison
if "fiscal_year" in df.columns and "revenue" in df.columns:
    fy = df.groupby("fiscal_year")["revenue"].sum().sort_index()
    fig, ax = plt.subplots(figsize=(7,4))
    fy.plot(kind="bar", ax=ax, color="#1D3557", edgecolor="white", rot=0)
    ax.set_title("Revenue by Fiscal Year", fontsize=13, fontweight="bold")
    ax.set_ylabel("Revenue (₹)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"₹{x/1e5:.0f}L"))
    plt.tight_layout()
    save("05_fiscal_year_revenue")

# Chart 6 — Top 5 parts monthly trend (by Description name)
if all(c in df.columns for c in ["part_name","date","quantity"]):
    top5 = df.groupby("part_name")["quantity"].sum().nlargest(5).index.tolist()
    fig, ax = plt.subplots(figsize=(14,5))
    for part in top5:
        sub = (df[df["part_name"]==part]
               .groupby(df[df["part_name"]==part]["date"].dt.to_period("M"))["quantity"]
               .sum())
        sub.index = sub.index.to_timestamp()
        ax.plot(sub.index, sub.values, marker=".", label=part[:35], linewidth=1.8)
    ax.set_title("Top 5 Parts — Monthly Sales Trend", fontsize=13, fontweight="bold")
    ax.set_ylabel("Units Sold")
    ax.legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    save("06_top5_parts_trend")

# Chart 7 — Sales by Car Model
if "car_model" in df.columns and "quantity" in df.columns:
    model_sales = df.groupby("car_model")["quantity"].sum().sort_values(ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(10, 5))
    model_sales.plot(kind="bar", ax=ax, color="#2A9D8F", edgecolor="white", rot=30)
    ax.set_title("Units Sold by Honda Car Model", fontsize=13, fontweight="bold")
    ax.set_ylabel("Total Quantity")
    plt.tight_layout()
    save("07_sales_by_model")

# Chart 8 — Category breakdown (Part_Type)
if "category" in df.columns and "quantity" in df.columns:
    cat_sales = df.groupby("category")["quantity"].sum().sort_values(ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(9, 5))
    cat_sales.plot(kind="bar", ax=ax, color="#E76F51", edgecolor="white", rot=30)
    ax.set_title("Units Sold by Part Category", fontsize=13, fontweight="bold")
    ax.set_ylabel("Total Quantity")
    plt.tight_layout()
    save("08_sales_by_category")

print(f"\n  {len(SAVED)} charts saved in  →  {OUTPUT_DIR}/")

# ─────────────────────────────────────────────
# DONE
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("✅  EDA COMPLETE")
print("="*60)
print(f"""
Files created:
  {CLEAN_CSV}
  data/processed/honda_monthly.csv
  {OUTPUT_DIR}/*.png   ({len(SAVED)} charts)

Next Step → Week 2: Forecasting
  Run: python forecasting/train_prophet.py
""")