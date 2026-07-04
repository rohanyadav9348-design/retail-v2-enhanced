# src/inventory.py
# ─────────────────────────────────────────────────────
# Inventory Optimisation Module  (Upgrade 4)
# Uses Economic Order Quantity (EOQ) formula
# EOQ = sqrt( (2 × D × S) / H )
#   D = annual demand (units)
#   S = ordering cost per order (£)
#   H = holding cost per unit per year (£)
# Standard operations research model used in supply chain
# ─────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs('outputs', exist_ok=True)

# Default cost assumptions (can be overridden)
DEFAULT_ORDER_COST   = 25.0   # £ per purchase order placed
DEFAULT_HOLDING_RATE = 0.20   # 20% of unit price per year (storage + opportunity cost)


def compute_eoq(annual_demand: float, order_cost: float,
                holding_cost_per_unit: float) -> float:
    """
    Economic Order Quantity formula.
    Returns optimal units to order each time.
    """
    if holding_cost_per_unit <= 0 or annual_demand <= 0:
        return 0.0
    return float(np.sqrt((2 * annual_demand * order_cost) / holding_cost_per_unit))


def compute_reorder_point(avg_daily_demand: float, lead_time_days: int = 7,
                           safety_stock_days: int = 14) -> float:
    """
    Reorder Point = avg_daily_demand × (lead_time + safety_stock_days)
    Order when stock falls to this level.
    """
    return avg_daily_demand * (lead_time_days + safety_stock_days)


def build_inventory_plan(df: pd.DataFrame,
                          order_cost: float = DEFAULT_ORDER_COST,
                          holding_rate: float = DEFAULT_HOLDING_RATE,
                          lead_time_days: int = 7,
                          top_n: int = 30) -> pd.DataFrame:
    """
    Build a full inventory plan for top N products.
    Calculates: EOQ, reorder point, days of stock, order frequency.
    """
    # Annual demand per product
    days_in_data = (df['invoice_date'].max() - df['invoice_date'].min()).days
    scale_factor = 365 / max(days_in_data, 1)

    product_stats = df.groupby(['stock_code', 'description']).agg(
        total_units   = ('quantity',    'sum'),
        total_revenue = ('total_sales', 'sum'),
        avg_price     = ('unit_price',  'mean'),
    ).reset_index()

    product_stats['annual_demand']   = (product_stats['total_units'] * scale_factor).round(0)
    product_stats['avg_daily_units'] = product_stats['total_units'] / max(days_in_data, 1)

    # EOQ calculation per product
    def _row_eoq(row):
        h = row['avg_price'] * holding_rate   # annual holding cost per unit
        return compute_eoq(row['annual_demand'], order_cost, h)

    product_stats['eoq_units']      = product_stats.apply(_row_eoq, axis=1).round(0).astype(int)
    product_stats['reorder_point']  = (
        product_stats['avg_daily_units'] * (lead_time_days + 14)
    ).round(0).astype(int)

    product_stats['orders_per_year'] = np.where(
        product_stats['eoq_units'] > 0,
        (product_stats['annual_demand'] / product_stats['eoq_units']).round(1),
        0
    )
    product_stats['days_between_orders'] = np.where(
        product_stats['orders_per_year'] > 0,
        (365 / product_stats['orders_per_year']).round(0).astype(int),
        0
    )

    # Total annual cost
    product_stats['annual_order_cost']   = product_stats['orders_per_year'] * order_cost
    product_stats['annual_holding_cost'] = (
        (product_stats['eoq_units'] / 2) * product_stats['avg_price'] * holding_rate
    )
    product_stats['total_annual_cost']   = (
        product_stats['annual_order_cost'] + product_stats['annual_holding_cost']
    ).round(2)

    # Sort by revenue contribution
    product_stats = product_stats.sort_values('total_revenue', ascending=False).head(top_n)
    product_stats = product_stats.reset_index(drop=True)
    product_stats['rank'] = product_stats.index + 1

    cols = ['rank', 'description', 'stock_code', 'avg_price',
            'annual_demand', 'eoq_units', 'reorder_point',
            'orders_per_year', 'days_between_orders', 'total_annual_cost']

    report = product_stats[cols].copy()
    report['avg_price']         = report['avg_price'].round(2)
    report['total_annual_cost'] = report['total_annual_cost'].round(2)

    report.to_csv('outputs/inventory_eoq_plan.csv', index=False)
    print(f"[EOQ] Inventory plan saved: outputs/inventory_eoq_plan.csv ({len(report)} products)")

    total_cost = report['total_annual_cost'].sum()
    print(f"[EOQ] Total estimated annual inventory cost: £{total_cost:,.2f}")
    return report


def plot_eoq_top(report: pd.DataFrame, top_n: int = 15):
    """Bar chart comparing EOQ order quantity vs reorder point."""
    top = report.head(top_n).copy()
    labels = [d[:30] + '…' if len(d) > 30 else d for d in top['description']]

    x = np.arange(len(labels))
    width = 0.4

    fig, ax = plt.subplots(figsize=(13, 7))
    bars1 = ax.barh(x + width/2, top['eoq_units'],  width, color='#3498db', label='EOQ (optimal order qty)')
    bars2 = ax.barh(x - width/2, top['reorder_point'], width, color='#e67e22', label='Reorder Point (trigger level)')

    ax.set_yticks(x)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('Units')
    ax.set_title(f'EOQ Inventory Plan — Top {top_n} Products\n'
                 'Order this many units (EOQ) when stock hits the reorder point',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig('outputs/15_eoq_inventory.png', dpi=150)
    plt.close()
    print("[EOQ] Saved: outputs/15_eoq_inventory.png")


def run_full_inventory(df: pd.DataFrame, top_n: int = 30) -> pd.DataFrame:
    """Full inventory optimisation pipeline."""
    print("\n[EOQ] Running Economic Order Quantity inventory optimisation...")
    print(f"[EOQ] Assumptions: Order cost = £{DEFAULT_ORDER_COST} | Holding rate = {DEFAULT_HOLDING_RATE*100:.0f}% p.a.")
    report = build_inventory_plan(df, top_n=top_n)
    plot_eoq_top(report)

    print("\n[EOQ] Top 5 products by order plan:")
    print(report[['rank', 'description', 'eoq_units', 'reorder_point',
                  'orders_per_year', 'total_annual_cost']].head(5).to_string(index=False))
    return report


if __name__ == '__main__':
    df = pd.read_csv('data/cleaned_retail.csv', parse_dates=['invoice_date'])
    run_full_inventory(df)
