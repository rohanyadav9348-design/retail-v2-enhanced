# src/forecaster.py
# ─────────────────────────────────────────────────────
# Sales Forecasting Module
# Uses Facebook Prophet for time-series forecasting
# Predicts next 30 days of daily revenue
# ─────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os
import joblib

os.makedirs('outputs', exist_ok=True)
os.makedirs('models', exist_ok=True)


def prepare_time_series(df: pd.DataFrame, freq: str = 'D') -> pd.DataFrame:
    """
    Aggregate sales into daily time series.
    Returns DataFrame with columns: ds (date), y (revenue)
    """
    # Ensure total_sales is numeric
    df = df.copy()
    df['total_sales'] = pd.to_numeric(df['total_sales'], errors='coerce')

    ts = (df.resample(freq, on='invoice_date')['total_sales']
            .sum()
            .reset_index()
            .rename(columns={'invoice_date': 'ds', 'total_sales': 'y'}))

    # Remove NaN and zero/negative sales days
    ts = ts.dropna()
    ts = ts[ts['y'] > 0]

    # Ensure proper data types
    ts['ds'] = pd.to_datetime(ts['ds'])
    ts['y'] = ts['y'].astype(float)

    print(f"[FORECAST] Time series prepared: {len(ts)} data points ({freq} frequency)")
    return ts


def train_prophet_model(ts: pd.DataFrame):
    """
    Train a Prophet model on the time series.
    Adds yearly and weekly seasonality automatically.
    """
    try:
        from prophet import Prophet
    except ImportError:
        raise ImportError("Run: pip install prophet")

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.05,   # flexibility of trend changes
        seasonality_prior_scale=10,
        interval_width=0.95             # 95% confidence interval
    )

    model.add_country_holidays(country_name='UK')

    print("[FORECAST] Training Prophet model...")
    model.fit(ts)
    print("[FORECAST] Training complete.")

    joblib.dump(model, 'models/prophet_model.pkl')
    print("[FORECAST] Model saved to models/prophet_model.pkl")

    return model


def load_prophet_model():
    """Load a previously saved Prophet model."""
    return joblib.load('models/prophet_model.pkl')


def forecast_next_n_days(model, periods: int = 30) -> pd.DataFrame:
    """
    Generate forecast for next N days.
    Returns forecast DataFrame with columns: ds, yhat, yhat_lower, yhat_upper
    """
    future = model.make_future_dataframe(periods=periods, freq='D')
    forecast = model.predict(future)
    forecast['yhat'] = forecast['yhat'].clip(lower=0)
    forecast['yhat_lower'] = forecast['yhat_lower'].clip(lower=0)
    forecast['yhat_upper'] = forecast['yhat_upper'].clip(lower=0)
    print(f"[FORECAST] Generated {periods}-day forecast.")
    return forecast


def plot_forecast(ts: pd.DataFrame, forecast: pd.DataFrame, periods: int = 30):
    """Plot actual vs predicted sales with confidence interval."""
    fig, ax = plt.subplots(figsize=(14, 6))

    # Actual data
    ax.plot(ts['ds'], ts['y'], color='steelblue', linewidth=1.5,
            label='Actual sales', zorder=3)

    # Forecast window only
    future_forecast = forecast.tail(periods)
    ax.plot(future_forecast['ds'], future_forecast['yhat'],
            color='darkorange', linewidth=2, linestyle='--',
            label=f'Forecast (next {periods} days)', zorder=4)

    # Confidence interval
    ax.fill_between(future_forecast['ds'],
                    future_forecast['yhat_lower'],
                    future_forecast['yhat_upper'],
                    alpha=0.2, color='darkorange', label='95% confidence interval')

    # Divider line
    last_actual = ts['ds'].max()
    ax.axvline(x=last_actual, color='red', linestyle=':', linewidth=1.5,
               label='Forecast start')

    ax.set_title(f'Sales Forecast — Next {periods} Days', fontsize=14, fontweight='bold')
    ax.set_xlabel('Date')
    ax.set_ylabel('Daily Revenue (£)')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'£{x:,.0f}'))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b %Y'))
    plt.xticks(rotation=30, ha='right')
    ax.legend(loc='upper left', fontsize=9)
    plt.tight_layout()
    plt.savefig('outputs/08_sales_forecast.png')
    plt.close()
    print("[FORECAST] Saved: 08_sales_forecast.png")


def plot_forecast_components(model, forecast: pd.DataFrame):
    """Plot trend + seasonality components from Prophet."""
    fig = model.plot_components(forecast)
    fig.suptitle('Forecast Components: Trend & Seasonality',
                 fontsize=13, fontweight='bold', y=1.01)
    fig.tight_layout()
    fig.savefig('outputs/09_forecast_components.png')
    plt.close()
    print("[FORECAST] Saved: 09_forecast_components.png")


def save_forecast_csv(forecast: pd.DataFrame, periods: int = 30):
    """Save the future forecast to a CSV file."""
    cols = ['ds', 'yhat', 'yhat_lower', 'yhat_upper']
    future_only = forecast.tail(periods)[cols].copy()
    future_only.columns = ['date', 'predicted_revenue', 'lower_bound', 'upper_bound']
    future_only['date'] = future_only['date'].dt.strftime('%Y-%m-%d')
    future_only = future_only.round(2)
    future_only.to_csv('outputs/forecast_30days.csv', index=False)
    print("[FORECAST] Saved: outputs/forecast_30days.csv")
    return future_only


def run_full_forecast(df: pd.DataFrame, periods: int = 30):
    """Full forecasting pipeline: prepare → train → predict → plot → save."""
    ts = prepare_time_series(df)
    model = train_prophet_model(ts)
    forecast = forecast_next_n_days(model, periods=periods)
    plot_forecast(ts, forecast, periods=periods)
    plot_forecast_components(model, forecast)
    future_df = save_forecast_csv(forecast, periods=periods)

    print(f"\n[FORECAST] Next {periods}-day revenue summary:")
    print(f"  Total predicted: £{future_df['predicted_revenue'].sum():,.2f}")
    print(f"  Daily average:   £{future_df['predicted_revenue'].mean():,.2f}")
    print(f"  Peak day:        {future_df.loc[future_df['predicted_revenue'].idxmax(), 'date']}")

    return model, forecast, future_df


if __name__ == '__main__':
    df = pd.read_csv('data/cleaned_retail.csv', parse_dates=['invoice_date'])
    run_full_forecast(df, periods=30)
