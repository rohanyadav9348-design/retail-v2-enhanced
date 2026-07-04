# src/rfm.py
# ─────────────────────────────────────────────────────
# RFM Customer Segmentation Module  (Upgrade 2)
# Segments customers by Recency, Frequency, Monetary
# Produces 4 groups: VIP Champions, Loyal Regulars,
#                    At-Risk, Lost Customers
# Used by Amazon, Myntra, every serious e-commerce team
# ─────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

os.makedirs('outputs', exist_ok=True)


def compute_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute RFM scores for each customer.
    R = days since last purchase (lower = better)
    F = number of distinct invoices (higher = better)
    M = total spend (higher = better)
    """
    snapshot_date = df['invoice_date'].max() + pd.Timedelta(days=1)

    rfm = df.groupby('customer_id').agg(
        recency   = ('invoice_date',  lambda x: (snapshot_date - x.max()).days),
        frequency = ('invoice_no',    'nunique'),
        monetary  = ('total_sales',   'sum'),
    ).reset_index()

    rfm['monetary'] = rfm['monetary'].round(2)

    def _safe_qcut(series, q, labels, reverse=False):
        try:
            result = pd.qcut(series, q=q, labels=labels, duplicates='drop')
            return result.astype(int)
        except Exception:
            ranks = series.rank(method='first')
            if reverse:
                labels = list(reversed(labels))
            return pd.qcut(ranks, q=q, labels=labels, duplicates='drop').astype(int)

    # Score each dimension 1–4  (4 = best)
    rfm['r_score'] = _safe_qcut(rfm['recency'], q=4, labels=[4, 3, 2, 1], reverse=False)
    rfm['f_score'] = _safe_qcut(rfm['frequency'], q=4, labels=[1, 2, 3, 4])
    rfm['m_score'] = _safe_qcut(rfm['monetary'],  q=4, labels=[1, 2, 3, 4])

    rfm['rfm_score'] = rfm['r_score'] + rfm['f_score'] + rfm['m_score']

    print(f"[RFM] Scored {len(rfm):,} customers.")
    return rfm


def assign_segments(rfm: pd.DataFrame) -> pd.DataFrame:
    """
    Assign business-meaningful segment labels based on RFM score.
    """
    def _label(row):
        r, f, m = row['r_score'], row['f_score'], row['m_score']
        if r >= 3 and f >= 3 and m >= 3:
            return 'VIP Champions'
        elif r >= 2 and f >= 2:
            return 'Loyal Regulars'
        elif r <= 2 and f >= 2:
            return 'At-Risk'
        else:
            return 'Lost Customers'

    rfm['segment'] = rfm.apply(_label, axis=1)

    counts = rfm['segment'].value_counts()
    print("[RFM] Segments:")
    for seg, n in counts.items():
        print(f"       {seg}: {n:,} customers")
    return rfm


def get_segment_actions(segment: str) -> str:
    """Return the recommended business action for a segment."""
    actions = {
        'VIP Champions':   "🏆 Reward with loyalty perks & early access to new products.",
        'Loyal Regulars':  "💚 Send personalised thank-you offers to increase basket size.",
        'At-Risk':         "⚠️  Launch win-back campaign — discount voucher within 7 days.",
        'Lost Customers':  "📧 Re-engagement email: 'We miss you' + strong incentive offer.",
    }
    return actions.get(segment, "No action defined.")


def plot_rfm_segments(rfm: pd.DataFrame):
    """Bubble chart: Recency vs Frequency, bubble size = Monetary."""
    segment_colors = {
        'VIP Champions':  '#2ecc71',
        'Loyal Regulars': '#3498db',
        'At-Risk':        '#e67e22',
        'Lost Customers': '#e74c3c',
    }

    fig, ax = plt.subplots(figsize=(12, 7))

    for seg, grp in rfm.groupby('segment'):
        ax.scatter(
            grp['recency'], grp['frequency'],
            s=np.clip(grp['monetary'] / 20, 20, 400),
            color=segment_colors.get(seg, 'gray'),
            alpha=0.55, label=seg, edgecolors='white', linewidths=0.4
        )

    ax.set_title('RFM Customer Segmentation', fontsize=14, fontweight='bold')
    ax.set_xlabel('Recency (days since last purchase) ← lower is better')
    ax.set_ylabel('Frequency (number of orders)')
    ax.legend(title='Segment', fontsize=9, title_fontsize=9)
    plt.tight_layout()
    plt.savefig('outputs/12_rfm_segments.png', dpi=150)
    plt.close()
    print("[RFM] Saved: outputs/12_rfm_segments.png")


def plot_segment_distribution(rfm: pd.DataFrame):
    """Donut chart of customer segment breakdown."""
    counts = rfm['segment'].value_counts()
    colors = ['#2ecc71', '#3498db', '#e67e22', '#e74c3c']

    fig, ax = plt.subplots(figsize=(8, 6))
    wedges, texts, autotexts = ax.pie(
        counts.values, labels=counts.index,
        autopct='%1.1f%%', colors=colors,
        startangle=140, pctdistance=0.82,
        wedgeprops=dict(width=0.5)
    )
    for t in autotexts:
        t.set_fontsize(10)
        t.set_fontweight('bold')

    ax.set_title('Customer Segments — Distribution', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('outputs/13_segment_distribution.png', dpi=150)
    plt.close()
    print("[RFM] Saved: outputs/13_segment_distribution.png")


def run_full_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """Full RFM pipeline: compute → segment → plot → return."""
    rfm = compute_rfm(df)
    rfm = assign_segments(rfm)
    plot_rfm_segments(rfm)
    plot_segment_distribution(rfm)

    rfm.to_csv('outputs/rfm_segments.csv', index=False)
    print("[RFM] Saved: outputs/rfm_segments.csv")

    print("\n[RFM] Recommended actions per segment:")
    for seg in rfm['segment'].unique():
        print(f"  {seg}: {get_segment_actions(seg)}")

    return rfm


if __name__ == '__main__':
    df = pd.read_csv('data/cleaned_retail.csv', parse_dates=['invoice_date'])
    run_full_rfm(df)
