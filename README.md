# AI-Powered Retail Intelligence System  v2.0

## What's new in v2 (vs v1)

| Module | v1 | v2 |
|--------|----|----|
| Forecasting | Prophet only | **Ensemble: Prophet + XGBoost + LSTM** |
| Customers | None | **RFM segmentation — VIP / Loyal / At-Risk / Lost** |
| Inventory | Priority score | **EOQ formula (operations research)** |
| Pricing | Historical view | **Elasticity model — raise or lower per product** |
| Actions | Charts only | **Decision Engine — specific time-bound actions** |
| Alerts | None | **Email alerts — restock, forecast drop, daily report** |
| Query | Click menus | **Natural language: "top 10 products by revenue"** |

## One-line viva answer
> "My previous version predicted sales. This version takes those predictions,
> combines them with customer behaviour, inventory levels, and pricing data,
> and automatically tells the business manager exactly what action to take —
> like a junior analyst that never sleeps."

## Project structure
```
retail_forecasting_v2/
├── app.py                        # Streamlit dashboard (10 pages)
├── run_pipeline.py               # Master pipeline script
├── requirements.txt
├── data/                         # Place dataset here
├── models/                       # Saved ML models
├── outputs/                      # All charts + CSVs saved here
└── src/
    ├── data_cleaner.py           # (unchanged)
    ├── eda.py                    # (unchanged)
    ├── forecaster.py             # (unchanged — Prophet)
    ├── anomaly.py                # (unchanged — Isolation Forest)
    ├── recommender.py            # (unchanged — restock priority)
    ├── ensemble_forecaster.py    # NEW — Prophet + XGBoost + LSTM
    ├── rfm.py                    # NEW — RFM customer segmentation
    ├── inventory.py              # NEW — EOQ inventory optimisation
    ├── pricing.py                # NEW — dynamic pricing engine
    ├── decision_engine.py        # NEW — converts forecasts to actions
    ├── nlq.py                    # NEW — natural language queries
    └── alerts.py                 # NEW — Gmail email alerts
```

## Setup
```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

pip install -r requirements.txt

# Place dataset at data/online_retail_II.xlsx then:
python run_pipeline.py          # run everything

streamlit run app.py            # launch dashboard
```

## Email alerts setup
```bash
# 1. Get a Gmail App Password:
#    https://myaccount.google.com/apppasswords

export ALERT_EMAIL="you@gmail.com"
export ALERT_PASSWORD="xxxx xxxx xxxx xxxx"
export ALERT_RECIPIENT="manager@company.com"

python run_pipeline.py  # alerts fire automatically
```

## Outputs
| File | Description |
|------|-------------|
| `outputs/ensemble_forecast.csv` | 30-day Prophet+XGB+LSTM forecast |
| `outputs/rfm_segments.csv` | All customers with RFM scores + segment |
| `outputs/inventory_eoq_plan.csv` | EOQ order plan per product |
| `outputs/pricing_recommendations.csv` | Price action per product |
| `outputs/decision_actions.csv` | Prioritised action briefing |
| `outputs/restock_recommendations.csv` | Top 30 products to restock |
| `outputs/anomaly_report.csv` | Detected anomaly days |
| `outputs/forecast_30days.csv` | Prophet forecast CSV |

## Tech stack
| Component | Technology |
|-----------|-----------|
| LSTM forecasting | TensorFlow / Keras |
| Ensemble model | Scikit-learn + XGBoost |
| RFM segmentation | Pandas + custom scoring |
| EOQ inventory | NumPy formula |
| NLQ engine | Regex + Pandas |
| Pricing elasticity | SciPy curve fitting |
| Decision engine | Rule engine + ML scores |
| Email alerts | Python smtplib (Gmail SMTP) |
| Dashboard | Streamlit |
