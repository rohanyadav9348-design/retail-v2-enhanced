# src/decision_engine.py
# ─────────────────────────────────────────────────────
# Decision Intelligence Engine  (Upgrade 1 — Core)
# Takes forecasts + inventory + customer data and
# converts them into specific, time-bound actions.
#
# Output examples:
#  "Order 240 units of Product X by Thursday —
#   stock runs out in 6 days at current velocity"
#  "Drop price of Product Y by 8% — elasticity
#   model shows volume recovery offsets margin loss"
#  "Send win-back campaign to 340 at-risk customers"
#
# This is what separates analytics from intelligence.
# ─────────────────────────────────────────────────────

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

os.makedirs('outputs', exist_ok=True)


# ── Decision 1: Inventory actions ────────────────────

def inventory_decisions(restock_report: pd.DataFrame,
                         eoq_report: pd.DataFrame = None) -> list:
    """
    Generate specific restock action cards.
    Uses restock priority + EOQ optimal quantities.
    """
    decisions = []
    today = datetime.today()

    for _, row in restock_report.iterrows():
        priority = str(row.get('priority_level', 'Low'))
        if priority not in ('Critical', 'High'):
            continue

        avg_daily = float(row.get('avg_daily_units', 1))
        days_until_stockout = int(row.get('suggested_units', 0) / max(avg_daily, 0.1))
        order_deadline = today + timedelta(days=max(days_until_stockout - 7, 1))

        # Pull EOQ quantity if available
        qty = int(row.get('suggested_units', 0))
        if eoq_report is not None and not eoq_report.empty:
            match = eoq_report[eoq_report['stock_code'] == row['stock_code']]
            if not match.empty:
                qty = int(match.iloc[0]['eoq_units'])

        cost_est = round(qty * float(row.get('avg_unit_price', 1)), 2)
        trend    = str(row.get('trend_label', 'Stable'))

        decisions.append({
            'type':        'INVENTORY',
            'priority':    priority,
            'icon':        '🚨' if priority == 'Critical' else '⚠️',
            'product':     row['description'],
            'stock_code':  row['stock_code'],
            'action':      f"Order {qty} units by {order_deadline.strftime('%A %d %b')}",
            'reason':      (f"Stock runs out in ~{days_until_stockout} days at current velocity "
                            f"({avg_daily:.1f} units/day). Trend: {trend}."),
            'cost_est':    f"£{cost_est:,.2f}",
            'urgency_days': days_until_stockout,
        })

    decisions.sort(key=lambda x: x['urgency_days'])
    print(f"[DECISION] {len(decisions)} inventory action(s) generated.")
    return decisions


# ── Decision 2: Pricing actions ───────────────────────

def pricing_decisions(pricing_report: pd.DataFrame) -> list:
    """Generate specific price change action cards."""
    decisions = []

    if pricing_report is None or pricing_report.empty:
        return decisions

    for _, row in pricing_report.iterrows():
        action = str(row.get('action', 'HOLD PRICE'))
        if action == 'HOLD PRICE':
            continue

        decisions.append({
            'type':       'PRICING',
            'priority':   'High' if abs(float(row.get('pct_change', 0))) >= 10 else 'Medium',
            'icon':       str(row.get('icon', '💰')),
            'product':    row['description'],
            'stock_code': row['stock_code'],
            'action':     (f"{action}: £{row['curr_price']} → £{row['new_price']} "
                           f"({row['pct_change']:+.0f}%)"),
            'reason':     row['rationale'],
            'impact':     f"Elasticity: {row['elasticity']:.2f}",
        })

    print(f"[DECISION] {len(decisions)} pricing action(s) generated.")
    return decisions


# ── Decision 3: Customer actions ──────────────────────

def customer_decisions(rfm: pd.DataFrame) -> list:
    """Generate CRM campaign action cards per segment."""
    if rfm is None or rfm.empty:
        return []

    decisions = []
    segment_actions = {
        'At-Risk': {
            'icon': '⚠️',
            'priority': 'High',
            'action_template': "Launch win-back campaign to {n} at-risk customers",
            'reason': "These customers used to buy regularly but have gone quiet. A 10–15% voucher within 7 days can recover 20–30% of them.",
        },
        'Lost Customers': {
            'icon': '📧',
            'priority': 'Medium',
            'action_template': "Send re-engagement email to {n} lost customers",
            'reason': "Haven't purchased in 90+ days. 'We miss you' email with strong incentive — low cost, some recoverable.",
        },
        'VIP Champions': {
            'icon': '🏆',
            'priority': 'Medium',
            'action_template': "Reward {n} VIP champions with early access or loyalty perks",
            'reason': "Your highest-value customers. Strengthen loyalty to prevent churn — far cheaper than acquiring new ones.",
        },
        'Loyal Regulars': {
            'icon': '💚',
            'priority': 'Low',
            'action_template': "Send personalised thank-you + upsell offer to {n} loyal customers",
            'reason': "Already engaged. A small personalised offer can increase average basket size by 10–20%.",
        },
    }

    seg_counts = rfm['segment'].value_counts().to_dict()

    for segment, meta in segment_actions.items():
        n = seg_counts.get(segment, 0)
        if n == 0:
            continue
        decisions.append({
            'type':     'CUSTOMER',
            'priority': meta['priority'],
            'icon':     meta['icon'],
            'segment':  segment,
            'action':   meta['action_template'].format(n=f"{n:,}"),
            'reason':   meta['reason'],
            'n_customers': n,
        })

    print(f"[DECISION] {len(decisions)} customer action(s) generated.")
    return decisions


# ── Decision 4: Forecast alert actions ───────────────

def forecast_decisions(forecast_df: pd.DataFrame,
                        historical_avg: float) -> list:
    """
    Compare upcoming forecast to historical average.
    Flag if next 7-day revenue looks significantly low or high.
    """
    decisions = []

    if forecast_df is None or forecast_df.empty:
        return decisions

    # Use 'ensemble' column if available, else 'predicted_revenue'
    rev_col = 'ensemble' if 'ensemble' in forecast_df.columns else 'predicted_revenue'
    next7    = forecast_df.head(7)[rev_col].sum()
    next30   = forecast_df.head(30)[rev_col].sum()
    expected7 = historical_avg * 7

    pct_diff = ((next7 - expected7) / expected7) * 100 if expected7 > 0 else 0

    if pct_diff <= -20:
        decisions.append({
            'type':     'FORECAST',
            'priority': 'Critical',
            'icon':     '📉',
            'action':   f"Revenue warning: next 7 days forecast £{next7:,.0f} — {abs(pct_diff):.0f}% below average",
            'reason':   "Forecast is significantly below historical daily average. Review promotions, check for supply issues, or plan a flash sale.",
            'next7':    round(next7, 2),
            'next30':   round(next30, 2),
            'pct_diff': round(pct_diff, 1),
        })
    elif pct_diff >= 20:
        decisions.append({
            'type':     'FORECAST',
            'priority': 'Medium',
            'icon':     '📈',
            'action':   f"Demand surge expected: next 7 days forecast £{next7:,.0f} — {pct_diff:.0f}% above average",
            'reason':   "Check stock levels for top products immediately. Ensure fulfilment capacity can handle higher demand.",
            'next7':    round(next7, 2),
            'next30':   round(next30, 2),
            'pct_diff': round(pct_diff, 1),
        })

    print(f"[DECISION] {len(decisions)} forecast alert(s) generated.")
    return decisions


# ── Master aggregator ─────────────────────────────────

def run_decision_engine(df: pd.DataFrame,
                         restock_report: pd.DataFrame = None,
                         eoq_report: pd.DataFrame = None,
                         pricing_report: pd.DataFrame = None,
                         rfm: pd.DataFrame = None,
                         forecast_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Collect all decisions from every module and produce a
    single prioritised action list — the manager's daily briefing.
    """
    print("\n[DECISION] Running Decision Intelligence Engine...")
    all_decisions = []

    if restock_report is not None and not restock_report.empty:
        all_decisions += inventory_decisions(restock_report, eoq_report)

    if pricing_report is not None and not pricing_report.empty:
        all_decisions += pricing_decisions(pricing_report)

    if rfm is not None and not rfm.empty:
        all_decisions += customer_decisions(rfm)

    if forecast_df is not None and not forecast_df.empty:
        hist_avg = df.resample('D', on='invoice_date')['total_sales'].sum().mean()
        all_decisions += forecast_decisions(forecast_df, hist_avg)

    # Sort: Critical → High → Medium → Low
    priority_order = {'Critical': 0, 'High': 1, 'Medium': 2, 'Low': 3}
    all_decisions.sort(key=lambda x: priority_order.get(x.get('priority', 'Low'), 3))

    decisions_df = pd.DataFrame(all_decisions)
    if not decisions_df.empty:
        decisions_df.to_csv('outputs/decision_actions.csv', index=False)
        print(f"[DECISION] {len(decisions_df)} total actions saved → outputs/decision_actions.csv")

        print(f"\n{'='*60}")
        print("  TODAY'S ACTION BRIEFING")
        print(f"{'='*60}")
        for i, d in enumerate(all_decisions[:8], 1):
            print(f"\n{i}. {d.get('icon','')} [{d.get('priority','').upper()}] {d.get('type','')}")
            print(f"   ACTION: {d.get('action','')}")
            print(f"   WHY:    {d.get('reason','')[:120]}")
    else:
        print("[DECISION] No critical actions flagged. Business as usual.")

    return decisions_df


if __name__ == '__main__':
    df = pd.read_csv('data/cleaned_retail.csv', parse_dates=['invoice_date'])
    from recommender import get_restock_report
    restock = get_restock_report(df)
    run_decision_engine(df, restock_report=restock)
