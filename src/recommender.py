# src/recommender.py
# ─────────────────────────────────────────────────────
# Restock Recommendation Engine
# Analyses recent sales velocity and stock turnover
# Recommends products to restock with priority levels
# ─────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs('outputs', exist_ok=True)


def calculate_product_metrics(df: pd.DataFrame, recent_days: int = 60) -> pd.DataFrame:
    """
    Calculate per-product sales metrics over recent N days.
    Metrics: total revenue, total units, avg daily units, sales days, trend
    """
    cutoff = df['invoice_date'].max() - pd.Timedelta(days=recent_days)
    recent = df[df['invoice_date'] >= cutoff].copy()

    metrics = recent.groupby(['stock_code', 'description']).agg(
        total_revenue   = ('total_sales', 'sum'),
        total_units     = ('quantity', 'sum'),
        sales_days      = ('invoice_date', lambda x: x.dt.date.nunique()),
        num_orders      = ('invoice_no', 'nunique'),
        avg_unit_price  = ('unit_price', 'mean'),
    ).reset_index()

    metrics['avg_daily_units']   = metrics['total_units'] / recent_days
    metrics['avg_revenue_per_day'] = metrics['total_revenue'] / recent_days
    metrics['sell_through_rate'] = metrics['sales_days'] / recent_days

    # Trend: compare last 30 days vs previous 30 days
    mid = df['invoice_date'].max() - pd.Timedelta(days=30)
    last30 = df[df['invoice_date'] >= mid].groupby('stock_code')['quantity'].sum()
    prev30 = df[(df['invoice_date'] >= cutoff) & (df['invoice_date'] < mid)]\
               .groupby('stock_code')['quantity'].sum()

    metrics['trend'] = metrics['stock_code'].map(
        (last30 / prev30.replace(0, np.nan)).round(2)
    ).fillna(1.0)

    metrics['trend_label'] = pd.cut(
        metrics['trend'],
        bins=[0, 0.7, 0.9, 1.1, 1.5, float('inf')],
        labels=['Declining fast', 'Declining', 'Stable', 'Growing', 'Surging']
    )

    print(f"[RESTOCK] Metrics calculated for {len(metrics)} products over last {recent_days} days")
    return metrics


def score_restock_priority(metrics: pd.DataFrame) -> pd.DataFrame:
    """
    Score each product for restock urgency (0–100).
    Higher score = restock sooner.

    Scoring logic:
    - High sell-through rate → more urgent
    - High daily unit velocity → more urgent
    - Growing/surging trend → more urgent
    - High revenue contribution → more urgent
    """
    m = metrics.copy()

    def norm(s):
        mn, mx = s.min(), s.max()
        return (s - mn) / (mx - mn + 1e-9)

    m['score_velocity']    = norm(m['avg_daily_units']) * 30
    m['score_sellthrough'] = norm(m['sell_through_rate']) * 25
    m['score_revenue']     = norm(m['total_revenue']) * 25
    trend_score_map = {
        'Surging': 20, 'Growing': 15, 'Stable': 10,
        'Declining': 5, 'Declining fast': 0
    }
    m['score_trend'] = m['trend_label'].map(trend_score_map).fillna(10).astype(float)

    m['priority_score'] = (
        m['score_velocity'] +
        m['score_sellthrough'] +
        m['score_revenue'] +
        m['score_trend']
    ).round(1)

    m['priority_level'] = pd.cut(
        m['priority_score'],
        bins=[0, 40, 60, 80, 100],
        labels=['Low', 'Medium', 'High', 'Critical']
    )

    m = m.sort_values('priority_score', ascending=False).reset_index(drop=True)
    m['rank'] = m.index + 1
    print("[RESTOCK] Priority scores calculated")
    return m


def suggest_restock_quantity(metrics: pd.DataFrame, lead_time_days: int = 7,
                              safety_stock_days: int = 14) -> pd.DataFrame:
    """
    Suggest how many units to restock per product.
    Formula: (avg_daily_units × (lead_time + safety_stock))
    """
    metrics['suggested_units'] = (
        metrics['avg_daily_units'] * (lead_time_days + safety_stock_days)
    ).round(0).astype(int)

    metrics['estimated_restock_cost'] = (
        metrics['suggested_units'] * metrics['avg_unit_price']
    ).round(2)

    return metrics


def get_restock_report(df: pd.DataFrame, top_n: int = 20,
                        recent_days: int = 60) -> pd.DataFrame:
    """Full restock pipeline. Returns top N products to restock."""
    metrics  = calculate_product_metrics(df, recent_days=recent_days)
    scored   = score_restock_priority(metrics)
    final    = suggest_restock_quantity(scored)

    report_cols = [
        'rank', 'description', 'stock_code',
        'priority_level', 'priority_score',
        'avg_daily_units', 'sell_through_rate',
        'trend_label', 'suggested_units',
        'avg_unit_price', 'estimated_restock_cost'
    ]
    report = final.head(top_n)[report_cols].copy()
    report['avg_daily_units']     = report['avg_daily_units'].round(1)
    report['sell_through_rate']   = (report['sell_through_rate'] * 100).round(1)
    report['estimated_restock_cost'] = report['estimated_restock_cost'].round(2)

    report.to_csv('outputs/restock_recommendations.csv', index=False)
    print(f"[RESTOCK] Saved: outputs/restock_recommendations.csv (top {top_n} products)")
    return report


def plot_restock_priorities(report: pd.DataFrame, top_n: int = 15):
    """Bar chart of restock priority scores for top N products."""
    top = report.head(top_n).copy()

    color_map = {'Critical': '#c0392b', 'High': '#e67e22',
                 'Medium': '#3498db', 'Low': '#27ae60'}
    colors = top['priority_level'].map(color_map).fillna('#95a5a6')

    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(top['description'], top['priority_score'],
                   color=colors.values)
    ax.invert_yaxis()

    for bar, score in zip(bars, top['priority_score']):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{score:.0f}', va='center', fontsize=9)

    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=v, label=k) for k, v in color_map.items()]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9,
              title='Priority level')

    ax.set_title(f'Top {top_n} Products to Restock (Priority Score)', fontsize=14,
                 fontweight='bold')
    ax.set_xlabel('Priority Score (0–100)')
    ax.set_xlim(0, 105)
    plt.tight_layout()
    plt.savefig('outputs/11_restock_priorities.png')
    plt.close()
    print("[RESTOCK] Saved: 11_restock_priorities.png")


def run_full_recommender(df: pd.DataFrame, top_n: int = 20):
    """End-to-end restock recommendation pipeline."""
    report = get_restock_report(df, top_n=top_n)
    plot_restock_priorities(report)

    print("\n[RESTOCK] Top 5 critical restock items:")
    critical_cols = ['rank', 'description', 'priority_level',
                     'suggested_units', 'estimated_restock_cost']
    print(report[critical_cols].head(5).to_string(index=False))

    return report


if __name__ == '__main__':
    df = pd.read_csv('data/cleaned_retail.csv', parse_dates=['invoice_date'])
    run_full_recommender(df)
