import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import warnings
import json
import os
import sys
from pathlib import Path

warnings.filterwarnings("ignore")

# Force immediate output flushing
sys.stdout.flush()
sys.stderr.flush()

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_DIR     = Path(__file__).resolve().parent.parent
CLEAN_CSV    = BASE_DIR / "data" / "processed" / "honda_cleaned.csv"
FORECAST_DIR = BASE_DIR / "data" / "processed" / "forecasts"
CHART_DIR    = BASE_DIR / "outputs" / "forecast_charts"
FORECAST_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)

# Parts to forecast (top business-critical parts)
TARGET_PARTS = [
    "Engine Oil - Diesel (100Ml)",
    "Engine Oil Synthetic- Petrol (100Ml)",
    "R-134A A C Gas",
    "Oil Filter Cartri",
    "Compressor Oil",
]

FORECAST_MONTHS = 6   # predict next 6 months

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("LOADING CLEANED DATA")
print("="*60)

df = pd.read_csv(CLEAN_CSV, parse_dates=["date"])
print(f"  Rows loaded    : {len(df):,}")
print(f"  Date range     : {df['date'].min().date()} to {df['date'].max().date()}")
sys.stdout.flush()

# ─────────────────────────────────────────────
# HELPER: Build monthly time series per part
# ─────────────────────────────────────────────
def get_monthly_series(df: pd.DataFrame, part_name: str) -> pd.DataFrame:
    """Returns clean monthly qty series for a single part."""
    sub = df[df["part_name"] == part_name].copy()
    monthly = (
        sub.groupby(sub["date"].dt.to_period("M"))["quantity"]
           .sum()
           .reset_index()
    )
    monthly.columns = ["period", "qty"]
    monthly["ds"] = monthly["period"].dt.to_timestamp()
    monthly = monthly.sort_values("ds").reset_index(drop=True)

    # Fill missing months with 0
    full_range = pd.date_range(monthly["ds"].min(), monthly["ds"].max(), freq="MS")
    monthly = monthly.set_index("ds", drop=True)
    monthly = monthly.reindex(full_range, fill_value=0)
    monthly.index.name = "ds"
    monthly = monthly.reset_index()
    # Keep only ds and qty columns
    monthly = monthly[["ds", "qty"]]
    return monthly

# ─────────────────────────────────────────────
# MODEL 1 — PROPHET
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("MODEL 1 : PROPHET FORECASTING")
print("="*60)
sys.stdout.flush()

try:
    from prophet import Prophet
    PROPHET_OK = True
except ImportError:
    print("  ⚠ Prophet not installed. Run: pip install prophet")
    PROPHET_OK = False

prophet_results = {}

if PROPHET_OK:
    for part in TARGET_PARTS:
        print(f"\n  Fitting Prophet -> {part[:50]}")
        sys.stdout.flush()
        ts = get_monthly_series(df, part)

        if len(ts) < 12:
            print(f"    ⚠ Only {len(ts)} months of data — skipping")
            continue

        # Prophet expects columns: ds, y
        prophet_df = ts.rename(columns={"qty": "y"})

        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            seasonality_mode="multiplicative",   # good for growing trends
            changepoint_prior_scale=0.1,
            seasonality_prior_scale=10,
        )

        # Add Indian festival / monsoon seasonality
        model.add_seasonality(
            name="monsoon",
            period=365.25,
            fourier_order=5
        )

        model.fit(prophet_df)

        # Forecast next N months
        future = model.make_future_dataframe(periods=FORECAST_MONTHS, freq="MS")
        forecast = model.predict(future)

        # Clip negatives
        forecast["yhat"]       = forecast["yhat"].clip(lower=0).round(0)
        forecast["yhat_lower"] = forecast["yhat_lower"].clip(lower=0).round(0)
        forecast["yhat_upper"] = forecast["yhat_upper"].clip(lower=0).round(0)

        # Evaluate on last 3 months (holdout)
        actual   = prophet_df["y"].values
        fitted   = forecast["yhat"].values[:len(actual)]
        mape = np.mean(np.abs((actual[actual>0] - fitted[actual>0]) / actual[actual>0])) * 100

        print(f"    MAPE (train) : {mape:.1f}%")
        print(f"    Forecast (next {FORECAST_MONTHS}m):")
        future_rows = forecast[forecast["ds"] > prophet_df["ds"].max()]
        for _, row in future_rows.iterrows():
            print(f"      {row['ds'].strftime('%b %Y')} : {row['yhat']:>8,.0f}  "
                  f"[{row['yhat_lower']:,.0f} – {row['yhat_upper']:,.0f}]")

        prophet_results[part] = {
            "model"   : model,
            "forecast": forecast,
            "ts"      : prophet_df,
            "mape"    : round(mape, 2),
        }

        # ── Plot ──────────────────────────────
        fig, ax = plt.subplots(figsize=(13, 4))
        ax.plot(prophet_df["ds"], prophet_df["y"],
                label="Actual", color="#1D3557", linewidth=2, marker="o", markersize=4)
        ax.plot(forecast["ds"], forecast["yhat"],
                label="Forecast", color="#E63946", linewidth=2, linestyle="--")
        ax.fill_between(forecast["ds"],
                        forecast["yhat_lower"], forecast["yhat_upper"],
                        alpha=0.15, color="#E63946", label="95% CI")

        # Vertical line at forecast start
        split = prophet_df["ds"].max()
        ax.axvline(split, color="gray", linestyle=":", linewidth=1.5)
        ax.text(split, ax.get_ylim()[1]*0.9, " Forecast →", color="gray", fontsize=9)

        ax.set_title(f"Prophet Forecast — {part[:50]}", fontsize=12, fontweight="bold")
        ax.set_ylabel("Units Sold")
        ax.legend()
        plt.tight_layout()
        safe_name = part[:30].replace(" ", "_").replace("/", "-")
        path = CHART_DIR / f"prophet_{safe_name}.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"    Chart saved  : {path.name}")

    print(f"\n  OK Prophet done for {len(prophet_results)} parts")

# ─────────────────────────────────────────────
# MODEL 2 — XGBOOST
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("MODEL 2 : XGBOOST FORECASTING")
print("="*60)
sys.stdout.flush()

try:
    from xgboost import XGBRegressor
    from sklearn.metrics import mean_absolute_percentage_error
    XGBOOST_OK = True
except ImportError:
    print("  ⚠ XGBoost not installed. Run: pip install xgboost scikit-learn")
    XGBOOST_OK = False

xgb_results = {}

def make_xgb_features(ts: pd.DataFrame) -> pd.DataFrame:
    """Create lag + calendar features for XGBoost."""
    df_feat = ts.copy()
    df_feat["month"]      = df_feat["ds"].dt.month
    df_feat["quarter"]    = df_feat["ds"].dt.quarter
    df_feat["year"]       = df_feat["ds"].dt.year

    # Lag features
    for lag in [1, 2, 3, 6, 12]:
        df_feat[f"lag_{lag}"] = df_feat["qty"].shift(lag)

    # Rolling stats
    df_feat["roll_mean_3"]  = df_feat["qty"].shift(1).rolling(3).mean()
    df_feat["roll_mean_6"]  = df_feat["qty"].shift(1).rolling(6).mean()
    df_feat["roll_std_3"]   = df_feat["qty"].shift(1).rolling(3).std()

    # Season flags
    df_feat["is_monsoon"]   = df_feat["month"].isin([6,7,8,9]).astype(int)
    df_feat["is_summer"]    = df_feat["month"].isin([3,4,5]).astype(int)
    df_feat["is_winter"]    = df_feat["month"].isin([11,12,1,2]).astype(int)

    df_feat.dropna(inplace=True)
    return df_feat

FEATURES = [
    "month","quarter","year",
    "lag_1","lag_2","lag_3","lag_6","lag_12",
    "roll_mean_3","roll_mean_6","roll_std_3",
    "is_monsoon","is_summer","is_winter"
]

if XGBOOST_OK:
    for part in TARGET_PARTS:
        print(f"\n  Fitting XGBoost -> {part[:50]}")
        sys.stdout.flush()
        ts = get_monthly_series(df, part)

        if len(ts) < 18:
            print(f"    ⚠ Only {len(ts)} months — skipping (need 18+)")
            continue

        feat_df = make_xgb_features(ts)
        X = feat_df[FEATURES]
        y = feat_df["qty"]

        # Train / test split (last 6 months = test)
        split_idx = len(feat_df) - 6
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        model = XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0,
        )
        model.fit(X_train, y_train,
                  eval_set=[(X_test, y_test)],
                  verbose=False)

        y_pred = model.predict(X_test).clip(0)
        mape = mean_absolute_percentage_error(y_test, y_pred) * 100
        print(f"    MAPE (test 6m): {mape:.1f}%")

        # ── Recursive future forecast ─────────
        last_known = ts.copy()
        future_preds = []
        for i in range(FORECAST_MONTHS):
            feat_row = make_xgb_features(last_known)
            if len(feat_row) == 0:
                break
            last_feat = feat_row[FEATURES].iloc[[-1]]
            # Update month/year for next month
            next_date  = last_known["ds"].iloc[-1] + pd.DateOffset(months=1)
            last_feat  = last_feat.copy()
            last_feat["month"]   = next_date.month
            last_feat["quarter"] = (next_date.month - 1) // 3 + 1
            last_feat["year"]    = next_date.year

            pred = float(model.predict(last_feat).clip(0)[0])
            future_preds.append({"ds": next_date, "qty": pred})

            # Append prediction as new row for next iteration
            new_row = pd.DataFrame([{"ds": next_date, "qty": pred}])
            last_known = pd.concat([last_known, new_row], ignore_index=True)

        future_df = pd.DataFrame(future_preds)
        print(f"    Forecast (next {FORECAST_MONTHS}m):")
        for _, row in future_df.iterrows():
            print(f"      {row['ds'].strftime('%b %Y')} : {row['qty']:>8,.0f}")

        xgb_results[part] = {
            "model"      : model,
            "future"     : future_df,
            "mape"       : round(mape, 2),
            "feat_import": dict(zip(FEATURES, model.feature_importances_)),
        }

        # ── Plot ──────────────────────────────
        fig, ax = plt.subplots(figsize=(13, 4))
        ax.plot(ts["ds"], ts["qty"],
                label="Actual", color="#1D3557", linewidth=2, marker="o", markersize=4)
        ax.plot(future_df["ds"], future_df["qty"],
                label="XGBoost Forecast", color="#2A9D8F", linewidth=2,
                linestyle="--", marker="s", markersize=5)

        ax.axvline(ts["ds"].max(), color="gray", linestyle=":", linewidth=1.5)
        ax.set_title(f"XGBoost Forecast — {part[:50]}", fontsize=12, fontweight="bold")
        ax.set_ylabel("Units Sold")
        ax.legend()
        plt.tight_layout()
        safe_name = part[:30].replace(" ", "_").replace("/", "-")
        path = CHART_DIR / f"xgboost_{safe_name}.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"    Chart saved  : {path.name}")

    print(f"\n  OK XGBoost done for {len(xgb_results)} parts")

# ─────────────────────────────────────────────
# STEP 3 — SAVE FORECAST SUMMARY (JSON for RAG)
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("SAVING FORECAST SUMMARY FOR RAG")
print("="*60)

summary = {}

for part in TARGET_PARTS:
    entry = {"part": part}

    if part in prophet_results:
        fc = prophet_results[part]["forecast"]
        hist = prophet_results[part]["ts"]
        future_fc = fc[fc["ds"] > hist["ds"].max()]
        entry["prophet"] = {
            "mape"    : prophet_results[part]["mape"],
            "forecast": [
                {
                    "month"      : r["ds"].strftime("%b %Y"),
                    "predicted"  : int(r["yhat"]),
                    "lower"      : int(r["yhat_lower"]),
                    "upper"      : int(r["yhat_upper"]),
                }
                for _, r in future_fc.iterrows()
            ]
        }

    if part in xgb_results:
        future_df = xgb_results[part]["future"]
        top_feats = sorted(
            xgb_results[part]["feat_import"].items(),
            key=lambda x: x[1], reverse=True
        )[:5]
        entry["xgboost"] = {
            "mape"             : xgb_results[part]["mape"],
            "top_features"     : [f[0] for f in top_feats],
            "forecast"         : [
                {"month": r["ds"].strftime("%b %Y"), "predicted": int(r["qty"])}
                for _, r in future_df.iterrows()
            ]
        }

    summary[part] = entry

json_path = FORECAST_DIR / "forecast_summary.json"
with open(json_path, "w") as f:
    json.dump(summary, f, indent=2)
print(f"  OK Forecast summary saved -> {json_path}")

# ─────────────────────────────────────────────
# STEP 4 — MODEL COMPARISON TABLE
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("MODEL COMPARISON - MAPE SCORES")
print("="*60)
print(f"  {'Part':<45}  {'Prophet':>8}  {'XGBoost':>8}")
print(f"  {'-'*45}  {'-'*8}  {'-'*8}")
for part in TARGET_PARTS:
    p_mape = f"{prophet_results[part]['mape']:.1f}%" if part in prophet_results else "  --"
    x_mape = f"{xgb_results[part]['mape']:.1f}%"    if part in xgb_results    else "  —"
    print(f"  {part[:45]:<45}  {p_mape:>8}  {x_mape:>8}")

print(f"""
===================================================
[OK] FORECASTING COMPLETE

Charts  ->  outputs/forecast_charts/
JSON    ->  data/processed/forecasts/

Next: Week 3 - RAG Pipeline
Run : python rag/ingest.py
===================================================""")