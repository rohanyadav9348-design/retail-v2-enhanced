# run_pipeline.py  (v2 — Upgraded)
# ─────────────────────────────────────────────────────
# Master pipeline — runs all 6 upgrades in order
# Usage: python run_pipeline.py
# ─────────────────────────────────────────────────────

import os, sys
sys.path.insert(0, 'src')

print("=" * 65)
print("  AI-Powered Retail Intelligence System  v2.0")
print("  Prophet + XGBoost + LSTM | RFM | EOQ | NLQ | Pricing | Alerts")
print("=" * 65)

DATA_PATH = 'data/online_retail_II.xlsx'
if not os.path.exists(DATA_PATH):
    alt = 'data/cleaned_retail.csv'
    if os.path.exists(alt):
        DATA_PATH = alt
        print(f"[INFO] Using pre-cleaned data: {alt}")
    else:
        print(f"\n[ERROR] Dataset not found at: {DATA_PATH}")
        print("Download from Kaggle and place it in the data/ folder.")
        sys.exit(1)

# ── Step 1: Data Cleaning ─────────────────────────────
print("\n[STEP 1] Data Cleaning")
print("-" * 40)
from data_cleaner import load_data, clean_data, get_summary
df = load_data(DATA_PATH)
df = clean_data(df)
df.to_csv('data/cleaned_retail.csv', index=False)
print("Summary:", get_summary(df))

# ── Step 2: EDA ───────────────────────────────────────
print("\n[STEP 2] Exploratory Data Analysis")
print("-" * 40)
from eda import run_full_eda
run_full_eda(df)

# ── Step 3: Ensemble Forecast (NEW — Prophet+XGB+LSTM) ─
print("\n[STEP 3] Ensemble Forecasting (Prophet + XGBoost + LSTM)")
print("-" * 40)
from ensemble_forecaster import run_ensemble_forecast
forecast_df = run_ensemble_forecast(df, periods=30, use_lstm=True)

# Also run classic Prophet for backward compatibility
from forecaster import run_full_forecast
model, forecast, future_df = run_full_forecast(df, periods=30)

# ── Step 4: Anomaly Detection ─────────────────────────
print("\n[STEP 4] Anomaly Detection")
print("-" * 40)
from anomaly import run_full_anomaly_detection
daily, anomaly_report = run_full_anomaly_detection(df)

# ── Step 5: Restock Recommendations ──────────────────
print("\n[STEP 5] Restock Recommendations")
print("-" * 40)
from recommender import run_full_recommender
restock_report = run_full_recommender(df)

# ── Step 6: RFM Customer Segmentation (NEW) ───────────
print("\n[STEP 6] RFM Customer Segmentation")
print("-" * 40)
from rfm import run_full_rfm
rfm = run_full_rfm(df)

# ── Step 7: EOQ Inventory Optimisation (NEW) ──────────
print("\n[STEP 7] EOQ Inventory Optimisation")
print("-" * 40)
from inventory import run_full_inventory
eoq_report = run_full_inventory(df)

# ── Step 8: Dynamic Pricing Engine (NEW) ─────────────
print("\n[STEP 8] Dynamic Pricing Engine")
print("-" * 40)
from pricing import run_full_pricing
pricing_report = run_full_pricing(df)

# ── Step 9: Decision Intelligence Engine (NEW) ────────
print("\n[STEP 9] Decision Intelligence Engine")
print("-" * 40)
from decision_engine import run_decision_engine
decisions_df = run_decision_engine(
    df,
    restock_report=restock_report,
    eoq_report=eoq_report,
    pricing_report=pricing_report,
    rfm=rfm,
    forecast_df=forecast_df
)

# ── Step 10: Email Alerts (NEW) ───────────────────────
print("\n[STEP 10] Email Alerts")
print("-" * 40)
from alerts import run_all_alerts, configure_alerts

# OPTION A — set via environment variables (recommended):
#   export ALERT_EMAIL="you@gmail.com"
#   export ALERT_PASSWORD="xxxx xxxx xxxx xxxx"   # 16-char App Password
#   export ALERT_RECIPIENT="manager@company.com"

# OPTION B — set directly here (for testing only):
# configure_alerts(
#     sender_email="you@gmail.com",
#     app_password="xxxx xxxx xxxx xxxx",
#     recipient="you@gmail.com"
# )

run_all_alerts(df, restock_report, forecast_df, decisions_df)

# ── Done ──────────────────────────────────────────────
print("\n" + "=" * 65)
print("  Pipeline Complete!")
print("=" * 65)
print("\nOutputs saved to outputs/:")
outputs = [
    "01–07  EDA charts (monthly trend, top products, heatmap…)",
    "08     sales_forecast.png            (Prophet)",
    "09     forecast_components.png",
    "10     anomaly_detection.png",
    "11     restock_priorities.png",
    "12     rfm_segments.png              (NEW)",
    "13     segment_distribution.png      (NEW)",
    "14     ensemble_forecast.png         (NEW — 3 models)",
    "15     eoq_inventory.png             (NEW — EOQ formula)",
    "16     price_elasticity.png          (NEW)",
    "17     pricing_actions.png           (NEW)",
    "---",
    "forecast_30days.csv",
    "ensemble_forecast.csv               (NEW)",
    "restock_recommendations.csv",
    "inventory_eoq_plan.csv              (NEW)",
    "rfm_segments.csv                    (NEW)",
    "pricing_recommendations.csv         (NEW)",
    "decision_actions.csv                (NEW)",
    "anomaly_report.csv",
]
for o in outputs:
    print(f"  {o}")

print("\nTo launch the web app:")
print("  streamlit run app.py")
