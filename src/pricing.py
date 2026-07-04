# src/pricing.py
# ─────────────────────────────────────────────────────
# Dynamic Pricing Engine  (Upgrade 6)
# Models price elasticity: how demand changes with price
# Recommends optimal price to maximise revenue or margin
# "Lower by 12% to clear slow stock" or
# "Raise by 6% — demand is inelastic here"
# Same logic used by Flipkart's hourly pricing algorithms
# ─────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import warnings, os

warnings.filterwarnings('ignore')
os.makedirs('outputs', exist_ok=True)


def compute_elasticity(df: pd.DataFrame, min_price_points: int = 5) -> pd.DataFrame:
    """
    Estimate price elasticity for each product.
    Elasticity = % change in demand / % change in price
    Uses log-log OLS regression: ln(qty) = a + b * ln(price)
    b = price elasticity coefficient
    """
    results = []

    for (code, desc), grp in df.groupby(['stock_code', 'description']):
        # Need enough price variation to fit a model
        price_var = grp.groupby('unit_price')['quantity'].sum().reset_index()
        if len(price_var) < min_price_points:
            continue

        price_var = price_var[price_var['unit_price'] > 0]
        price_var = price_var[price_var['quantity'] > 0]
        if len(price_var) < min_price_points:
            continue

        try:
            ln_p = np.log(price_var['unit_price'].values)
            ln_q = np.log(price_var['quantity'].values)
            slope, intercept, r, p_val, _ = stats.linregress(ln_p, ln_q)

            results.append({
                'stock_code':   code,
                'description':  desc,
                'elasticity':   round(slope, 3),       # negative = normal demand curve
                'r_squared':    round(r**2, 3),
                'avg_price':    round(grp['unit_price'].mean(), 2),
                'avg_qty_day':  round(grp['quantity'].sum() /
                                       max((grp['invoice_date'].max() -
                                            grp['invoice_date'].min()).days, 1), 2),
                'total_revenue': round(grp['total_sales'].sum(), 2),
            })
        except Exception:
            continue

    elast_df = pd.DataFrame(results)
    print(f"[PRICING] Elasticity computed for {len(elast_df)} products.")
    return elast_df


def classify_elasticity(elast_df: pd.DataFrame) -> pd.DataFrame:
    """
    Classify each product's demand sensitivity.
    Elasticity < -1.5  → Highly elastic (price-sensitive)
    -1.5 to -0.5       → Elastic
    -0.5 to 0          → Inelastic (demand barely changes with price)
    > 0                → Anomalous (Giffen / data noise)
    """
    def _label(e):
        if e < -1.5:  return 'Highly Elastic'
        elif e < -0.5: return 'Elastic'
        elif e < 0:   return 'Inelastic'
        else:         return 'Anomalous'

    elast_df['elasticity_type'] = elast_df['elasticity'].apply(_label)
    return elast_df


def recommend_price_action(row: pd.Series) -> dict:
    """
    Given a product's elasticity and inventory context,
    recommend a specific price action with rationale.
    """
    e    = row['elasticity']
    etyp = row['elasticity_type']
    curr = row['avg_price']

    if etyp == 'Highly Elastic':
        # Drop price → demand jumps → more revenue
        new_price  = round(curr * 0.88, 2)
        pct_change = -12
        action     = 'LOWER PRICE'
        rationale  = f"Demand is very price-sensitive (ε={e:.2f}). A 12% price drop should drive enough volume to increase total revenue."
        icon       = '📉'
    elif etyp == 'Elastic':
        new_price  = round(curr * 0.95, 2)
        pct_change = -5
        action     = 'SLIGHT DISCOUNT'
        rationale  = f"Moderately elastic (ε={e:.2f}). A small 5% reduction can lift units sold and improve sell-through rate."
        icon       = '💛'
    elif etyp == 'Inelastic':
        new_price  = round(curr * 1.06, 2)
        pct_change = +6
        action     = 'RAISE PRICE'
        rationale  = f"Demand is inelastic (ε={e:.2f}). Customers will still buy at a 6% higher price — improving margin without losing significant volume."
        icon       = '📈'
    else:
        new_price  = curr
        pct_change = 0
        action     = 'HOLD PRICE'
        rationale  = "Data pattern is inconclusive. Keep current price and monitor."
        icon       = '⏸️'

    return {
        'action':     action,
        'icon':       icon,
        'curr_price': curr,
        'new_price':  new_price,
        'pct_change': pct_change,
        'rationale':  rationale,
    }


def build_pricing_report(df: pd.DataFrame, top_n: int = 30) -> pd.DataFrame:
    """Full pricing pipeline: compute elasticity → classify → recommend."""
    elast_df = compute_elasticity(df)
    if elast_df.empty:
        print("[PRICING] Not enough price variation in data to compute elasticity.")
        return pd.DataFrame()

    elast_df = classify_elasticity(elast_df)

    actions = elast_df.apply(recommend_price_action, axis=1, result_type='expand')
    report  = pd.concat([elast_df, actions], axis=1)

    # Sort by revenue contribution (biggest impact first)
    report = report.sort_values('total_revenue', ascending=False).head(top_n).reset_index(drop=True)
    report['rank'] = report.index + 1

    report.to_csv('outputs/pricing_recommendations.csv', index=False)
    print(f"[PRICING] Saved: outputs/pricing_recommendations.csv")

    # Summary
    action_counts = report['action'].value_counts()
    print("\n[PRICING] Recommended actions:")
    for act, cnt in action_counts.items():
        print(f"   {act}: {cnt} products")

    return report


def plot_elasticity_distribution(report: pd.DataFrame):
    """Scatter plot: price vs elasticity type."""
    if report.empty:
        return

    color_map = {
        'Highly Elastic': '#e74c3c',
        'Elastic':        '#e67e22',
        'Inelastic':      '#2ecc71',
        'Anomalous':      '#95a5a6',
    }

    fig, ax = plt.subplots(figsize=(11, 6))
    for etype, grp in report.groupby('elasticity_type'):
        ax.scatter(grp['avg_price'], grp['elasticity'],
                   label=etype, color=color_map.get(etype, 'gray'),
                   s=np.clip(grp['total_revenue'] / 500, 30, 300),
                   alpha=0.7, edgecolors='white', linewidths=0.5)

    ax.axhline(y=0,    color='gray',  linestyle='--', lw=1, alpha=0.5)
    ax.axhline(y=-1.0, color='black', linestyle=':',  lw=1, alpha=0.4, label='Elasticity = -1 (unit elastic)')
    ax.set_xlabel('Current Average Price (£)')
    ax.set_ylabel('Price Elasticity of Demand')
    ax.set_title('Price Elasticity Analysis\n(bubble size = revenue contribution)',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig('outputs/16_price_elasticity.png', dpi=150)
    plt.close()
    print("[PRICING] Saved: outputs/16_price_elasticity.png")


def plot_pricing_actions(report: pd.DataFrame, top_n: int = 15):
    """Horizontal bar chart showing price change recommendations."""
    if report.empty:
        return

    top = report.head(top_n).copy()
    top['label'] = top['description'].str[:30]

    colors = top['pct_change'].apply(
        lambda x: '#2ecc71' if x > 0 else ('#e74c3c' if x < -8 else '#e67e22')
    )

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.barh(top['label'][::-1], top['pct_change'][::-1], color=colors[::-1].values)
    ax.axvline(x=0, color='black', lw=1)
    ax.set_xlabel('Recommended Price Change (%)')
    ax.set_title(f'Dynamic Pricing Recommendations — Top {top_n} Products',
                 fontsize=12, fontweight='bold')
    for bar, pct in zip(bars, top['pct_change'][::-1]):
        xpos = bar.get_width() + 0.3 if pct >= 0 else bar.get_width() - 0.3
        ax.text(xpos, bar.get_y() + bar.get_height()/2,
                f'{pct:+.0f}%', va='center', fontsize=8,
                ha='left' if pct >= 0 else 'right')
    plt.tight_layout()
    plt.savefig('outputs/17_pricing_actions.png', dpi=150)
    plt.close()
    print("[PRICING] Saved: outputs/17_pricing_actions.png")


def run_full_pricing(df: pd.DataFrame, top_n: int = 30) -> pd.DataFrame:
    """Full dynamic pricing pipeline."""
    print("\n[PRICING] Running dynamic pricing engine...")
    report = build_pricing_report(df, top_n=top_n)
    if not report.empty:
        plot_elasticity_distribution(report)
        plot_pricing_actions(report)
    return report


if __name__ == '__main__':
    df = pd.read_csv('data/cleaned_retail.csv', parse_dates=['invoice_date'])
    run_full_pricing(df)
