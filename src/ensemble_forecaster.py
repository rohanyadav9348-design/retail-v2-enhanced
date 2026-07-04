# src/ensemble_forecaster.py
# ─────────────────────────────────────────────────────
# Ensemble Forecasting Module  (Upgrade 3)
# Combines 3 models: Prophet + XGBoost + LSTM
# Final forecast = weighted average of all three
# More accurate than any single model alone
# ─────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
import os

warnings.filterwarnings('ignore')
os.makedirs('outputs', exist_ok=True)
os.makedirs('models', exist_ok=True)


# ── Feature engineering helpers ───────────────────────

def make_features(ts: pd.DataFrame) -> pd.DataFrame:
    """Add calendar + lag features for XGBoost."""
    df = ts.copy()
    df['dayofweek']  = df['ds'].dt.dayofweek
    df['month']      = df['ds'].dt.month
    df['quarter']    = df['ds'].dt.quarter
    df['dayofyear']  = df['ds'].dt.dayofyear
    df['weekofyear'] = df['ds'].dt.isocalendar().week.astype(int)

    for lag in [7, 14, 21, 28]:
        df[f'lag_{lag}'] = df['y'].shift(lag)

    df['rolling_mean_7']  = df['y'].shift(1).rolling(7).mean()
    df['rolling_mean_14'] = df['y'].shift(1).rolling(14).mean()
    df['rolling_std_7']   = df['y'].shift(1).rolling(7).std()

    return df.dropna()


# ── Model 1: Prophet ──────────────────────────────────

def _prophet_forecast(ts: pd.DataFrame, periods: int) -> np.ndarray:
    try:
        from prophet import Prophet
    except ImportError:
        raise ImportError("Run: pip install prophet")

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
        interval_width=0.95
    )
    model.add_country_holidays(country_name='UK')
    model.fit(ts[['ds', 'y']])

    future   = model.make_future_dataframe(periods=periods, freq='D')
    forecast = model.predict(future)
    preds    = forecast['yhat'].values[-periods:]
    preds    = np.clip(preds, 0, None)

    print(f"[ENSEMBLE] Prophet done. Avg: £{preds.mean():,.0f}/day")
    return preds


# ── Model 2: XGBoost ──────────────────────────────────

def _xgboost_forecast(ts: pd.DataFrame, periods: int) -> np.ndarray:
    try:
        from xgboost import XGBRegressor
    except ImportError:
        raise ImportError("Run: pip install xgboost")

    feat_df = make_features(ts)
    feature_cols = [c for c in feat_df.columns if c not in ['ds', 'y']]

    X = feat_df[feature_cols].values
    y = feat_df['y'].values

    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0
    )
    model.fit(X, y)

    # Walk-forward prediction for future periods
    history = ts['y'].tolist()
    last_date = ts['ds'].max()
    preds = []

    for i in range(1, periods + 1):
        future_date = last_date + pd.Timedelta(days=i)
        row = {
            'dayofweek':  future_date.dayofweek,
            'month':      future_date.month,
            'quarter':    future_date.quarter,
            'dayofyear':  future_date.day_of_year,
            'weekofyear': future_date.isocalendar().week,
        }
        for lag in [7, 14, 21, 28]:
            idx = len(history) - lag
            row[f'lag_{lag}'] = history[idx] if idx >= 0 else 0

        recent = history[-7:] if len(history) >= 7 else history
        row['rolling_mean_7']  = np.mean(recent)
        row['rolling_std_7']   = np.std(recent) if len(recent) > 1 else 0
        row['rolling_mean_14'] = np.mean(history[-14:]) if len(history) >= 14 else np.mean(history)

        x_pred = np.array([[row[c] for c in feature_cols]])
        p = float(model.predict(x_pred)[0])
        p = max(0, p)
        preds.append(p)
        history.append(p)

    preds = np.array(preds)
    print(f"[ENSEMBLE] XGBoost done. Avg: £{preds.mean():,.0f}/day")
    return preds


# ── Model 3: LSTM ─────────────────────────────────────

def _lstm_forecast(ts: pd.DataFrame, periods: int, lookback: int = 30) -> np.ndarray:
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        tf.get_logger().setLevel('ERROR')
    except ImportError:
        raise ImportError("Run: pip install tensorflow")

    values = ts['y'].values.astype(float)

    # Normalise
    mu, sigma = values.mean(), values.std() + 1e-9
    scaled = (values - mu) / sigma

    # Build sequences
    X_seq, y_seq = [], []
    for i in range(lookback, len(scaled)):
        X_seq.append(scaled[i - lookback:i])
        y_seq.append(scaled[i])
    X_seq = np.array(X_seq).reshape(-1, lookback, 1)
    y_seq = np.array(y_seq)

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(lookback, 1)),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_seq, y_seq, epochs=20, batch_size=16, verbose=0,
              validation_split=0.1)

    # Predict future
    window = list(scaled[-lookback:])
    preds_scaled = []
    for _ in range(periods):
        x_in = np.array(window[-lookback:]).reshape(1, lookback, 1)
        p = float(model.predict(x_in, verbose=0)[0][0])
        preds_scaled.append(p)
        window.append(p)

    preds = np.array(preds_scaled) * sigma + mu
    preds = np.clip(preds, 0, None)
    print(f"[ENSEMBLE] LSTM done. Avg: £{preds.mean():,.0f}/day")
    return preds


# ── Ensemble combiner ─────────────────────────────────

def run_ensemble_forecast(df: pd.DataFrame, periods: int = 30,
                           use_lstm: bool = True) -> pd.DataFrame:
    """
    Run all models and combine with weighted average.
    Prophet: 0.40 | XGBoost: 0.35 | LSTM: 0.25
    Returns DataFrame with future dates + ensemble forecast.
    """
    from forecaster import prepare_time_series
    ts = prepare_time_series(df)

    print("\n[ENSEMBLE] Running 3-model ensemble forecast...")
    print(f"[ENSEMBLE] Training on {len(ts)} days of data → predicting {periods} days ahead\n")

    prophet_preds  = _prophet_forecast(ts, periods)
    xgb_preds      = _xgboost_forecast(ts, periods)

    lstm_preds = None
    weights_used = "Prophet 55% + XGBoost 45% (LSTM skipped)"

    if use_lstm and len(ts) >= 60:
        try:
            lstm_preds = _lstm_forecast(ts, periods)
            ensemble   = 0.40 * prophet_preds + 0.35 * xgb_preds + 0.25 * lstm_preds
            weights_used = "Prophet 40% + XGBoost 35% + LSTM 25%"
        except ImportError as e:
            print(f"[ENSEMBLE] LSTM skipped: {e}")
            ensemble = 0.55 * prophet_preds + 0.45 * xgb_preds
            print("[ENSEMBLE] Falling back to Prophet + XGBoost ensemble.")
    else:
        ensemble   = 0.55 * prophet_preds + 0.45 * xgb_preds
        if use_lstm and len(ts) < 60:
            print("[ENSEMBLE] LSTM skipped because not enough data.")
        else:
            print("[ENSEMBLE] LSTM disabled; using Prophet + XGBoost only.")

    future_dates = pd.date_range(
        start=ts['ds'].max() + pd.Timedelta(days=1),
        periods=periods, freq='D'
    )

    result = pd.DataFrame({
        'date':            future_dates,
        'prophet':         prophet_preds.round(2),
        'xgboost':         xgb_preds.round(2),
        'lstm':            lstm_preds.round(2) if lstm_preds is not None else np.nan,
        'ensemble':        ensemble.round(2),
    })

    result.to_csv('outputs/ensemble_forecast.csv', index=False)
    print(f"\n[ENSEMBLE] Weights: {weights_used}")
    print(f"[ENSEMBLE] Total predicted: £{result['ensemble'].sum():,.2f}")
    print(f"[ENSEMBLE] Daily average:   £{result['ensemble'].mean():,.2f}")
    print(f"[ENSEMBLE] Saved: outputs/ensemble_forecast.csv")

    _plot_ensemble(ts, result, periods)
    return result


def _plot_ensemble(ts: pd.DataFrame, result: pd.DataFrame, periods: int):
    """Plot actual history + all model forecasts."""
    fig, ax = plt.subplots(figsize=(15, 6))

    # Actual
    ax.plot(ts['ds'], ts['y'], color='steelblue', lw=1.5,
            label='Actual sales', zorder=3)

    last = ts['ds'].max()
    ax.axvline(x=last, color='red', linestyle=':', lw=1.5, label='Forecast start')

    # Individual models (faint)
    ax.plot(result['date'], result['prophet'], color='#95a5a6', lw=1,
            linestyle='--', alpha=0.6, label='Prophet')
    ax.plot(result['date'], result['xgboost'], color='#9b59b6', lw=1,
            linestyle='--', alpha=0.6, label='XGBoost')
    if result['lstm'].notna().any():
        ax.plot(result['date'], result['lstm'], color='#1abc9c', lw=1,
                linestyle='--', alpha=0.6, label='LSTM')

    # Ensemble (bold)
    ax.plot(result['date'], result['ensemble'], color='darkorange', lw=2.5,
            label='Ensemble (combined)', zorder=5)

    ax.set_title(f'Ensemble Sales Forecast — Next {periods} Days\n'
                 '(Prophet + XGBoost + LSTM weighted average)',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Date')
    ax.set_ylabel('Daily Revenue (£)')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'£{x:,.0f}'))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b %Y'))
    plt.xticks(rotation=30, ha='right')
    ax.legend(loc='upper left', fontsize=9)
    plt.tight_layout()
    plt.savefig('outputs/14_ensemble_forecast.png', dpi=150)
    plt.close()
    print("[ENSEMBLE] Saved: outputs/14_ensemble_forecast.png")


if __name__ == '__main__':
    df = pd.read_csv('data/cleaned_retail.csv', parse_dates=['invoice_date'])
    run_ensemble_forecast(df, periods=30)
