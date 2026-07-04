# src/anomaly.py
# ─────────────────────────────────────────────────────
# Anomaly Detection Module
# Uses Isolation Forest to detect unusual sales days
# Flags sudden drops and spikes in revenue
# ─────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
import os

os.makedirs('outputs', exist_ok=True)
os.makedirs('models', exist_ok=True)


def build_daily_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build daily feature matrix for anomaly detection.
    Features: revenue, quantity, num_orders, avg_order_value, num_products
    """
    daily = df.resample('D', on='invoice_date').agg(
        revenue     = ('total_sales', 'sum'),
        quantity    = ('quantity', 'sum'),
        num_orders  = ('invoice_no', 'nunique'),
        num_products= ('stock_code', 'nunique'),
    ).reset_index()

    daily['avg_order_value'] = daily['revenue'] / daily['num_orders'].replace(0, np.nan)
    daily['avg_order_value'].fillna(0, inplace=True)

    # Add rolling mean deviation as a feature
    daily['rolling_mean_7d'] = daily['revenue'].rolling(7, min_periods=1).mean()
    daily['deviation_from_mean'] = daily['revenue'] - daily['rolling_mean_7d']

    # Remove days with zero sales (weekends/closures)
    daily = daily[daily['revenue'] > 0].reset_index(drop=True)

    print(f"[ANOMALY] Feature matrix built: {len(daily)} daily records")
    return daily


def detect_anomalies(daily: pd.DataFrame, contamination: float = 0.05) -> pd.DataFrame:
    """
    Train Isolation Forest and label anomalous days.
    contamination: expected fraction of anomalies (5% default)
    Returns daily DataFrame with added columns:
        anomaly_score, is_anomaly, anomaly_type
    """
    feature_cols = ['revenue', 'quantity', 'num_orders',
                    'avg_order_value', 'deviation_from_mean']

    X = daily[feature_cols].fillna(0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_scaled)

    daily['anomaly_score'] = model.decision_function(X_scaled)  # lower = more anomalous
    daily['is_anomaly']    = model.predict(X_scaled) == -1       # True = anomaly

    # Classify type: spike vs drop
    mean_rev = daily['revenue'].mean()
    daily['anomaly_type'] = 'normal'
    daily.loc[daily['is_anomaly'] & (daily['revenue'] > mean_rev), 'anomaly_type'] = 'spike'
    daily.loc[daily['is_anomaly'] & (daily['revenue'] < mean_rev), 'anomaly_type'] = 'drop'

    # Save models
    joblib.dump(model,  'models/isolation_forest.pkl')
    joblib.dump(scaler, 'models/anomaly_scaler.pkl')

    n_anomalies = daily['is_anomaly'].sum()
    n_spikes = (daily['anomaly_type'] == 'spike').sum()
    n_drops  = (daily['anomaly_type'] == 'drop').sum()
    print(f"[ANOMALY] Detected {n_anomalies} anomalies: {n_spikes} spikes, {n_drops} drops")

    return daily


def plot_anomalies(daily: pd.DataFrame):
    """Plot daily revenue with anomalies highlighted."""
    fig, ax = plt.subplots(figsize=(14, 6))

    # Normal days
    normal = daily[daily['is_anomaly'] == False]
    ax.plot(daily['invoice_date'], daily['revenue'],
            color='steelblue', linewidth=1.2, alpha=0.7, label='Daily revenue', zorder=2)

    # 7-day rolling average
    ax.plot(daily['invoice_date'], daily['rolling_mean_7d'],
            color='gray', linewidth=1.5, linestyle='--',
            alpha=0.6, label='7-day rolling average', zorder=3)

    # Spikes
    spikes = daily[daily['anomaly_type'] == 'spike']
    ax.scatter(spikes['invoice_date'], spikes['revenue'],
               color='darkorange', s=80, zorder=5, label=f'Sales spike ({len(spikes)})')

    # Drops
    drops = daily[daily['anomaly_type'] == 'drop']
    ax.scatter(drops['invoice_date'], drops['revenue'],
               color='crimson', s=80, marker='v', zorder=5,
               label=f'Sales drop ({len(drops)})')

    ax.set_title('Sales Anomaly Detection — Spikes & Drops', fontsize=14, fontweight='bold')
    ax.set_xlabel('Date')
    ax.set_ylabel('Daily Revenue (£)')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'£{x:,.0f}'))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    plt.xticks(rotation=30, ha='right')
    ax.legend(loc='upper left', fontsize=9)
    plt.tight_layout()
    plt.savefig('outputs/10_anomaly_detection.png')
    plt.close()
    print("[ANOMALY] Saved: 10_anomaly_detection.png")


def get_anomaly_report(daily: pd.DataFrame) -> pd.DataFrame:
    """Return a summary table of all detected anomalies."""
    anomalies = daily[daily['is_anomaly']].copy()
    anomalies = anomalies[['invoice_date', 'revenue', 'num_orders',
                            'anomaly_type', 'anomaly_score']].copy()
    anomalies.columns = ['date', 'revenue', 'num_orders', 'type', 'anomaly_score']
    anomalies['revenue'] = anomalies['revenue'].round(2)
    anomalies['anomaly_score'] = anomalies['anomaly_score'].round(4)
    anomalies = anomalies.sort_values('anomaly_score')  # most anomalous first
    anomalies.to_csv('outputs/anomaly_report.csv', index=False)
    print("[ANOMALY] Saved: outputs/anomaly_report.csv")
    return anomalies


def run_full_anomaly_detection(df: pd.DataFrame, contamination: float = 0.05):
    """Full anomaly pipeline: features → detect → plot → report."""
    daily  = build_daily_features(df)
    daily  = detect_anomalies(daily, contamination=contamination)
    plot_anomalies(daily)
    report = get_anomaly_report(daily)

    print("\n[ANOMALY] Top 5 most anomalous days:")
    print(report.head(5).to_string(index=False))

    return daily, report


if __name__ == '__main__':
    df = pd.read_csv('data/cleaned_retail.csv', parse_dates=['invoice_date'])
    run_full_anomaly_detection(df)
