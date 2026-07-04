# src/nlq.py
# ─────────────────────────────────────────────────────
# Natural Language Query Engine  (Upgrade 5)
# Type plain-English questions → get answers + charts
# No LLM API required — regex + Pandas pattern matching
# Examples:
#   "Which products will run out of stock this week?"
#   "Show me sales for the last 30 days"
#   "Which customers haven't bought in 60 days?"
#   "Top 10 products by revenue"
#   "Sales by country"
# ─────────────────────────────────────────────────────

import re
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io, base64
from datetime import datetime, timedelta


# ── Query parser ──────────────────────────────────────

def _extract_number(text: str, default: int = 10) -> int:
    """Extract first integer from text, e.g. 'top 5 products' → 5."""
    m = re.search(r'\b(\d+)\b', text)
    return int(m.group(1)) if m else default


def _extract_days(text: str, default: int = 30) -> int:
    """Extract day count from text, e.g. 'last 60 days' → 60."""
    m = re.search(r'(\d+)\s*day', text)
    return int(m.group(1)) if m else default


def _fig_to_base64(fig) -> str:
    """Convert matplotlib figure to base64 PNG string (for Streamlit display)."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=130)
    buf.seek(0)
    plt.close(fig)
    return base64.b64encode(buf.read()).decode()


# ── Query handlers ────────────────────────────────────

def _query_top_products(df: pd.DataFrame, query: str) -> dict:
    n = _extract_number(query, 10)
    col = 'total_sales' if 'revenue' in query or 'sales' in query else 'quantity'
    label = 'Revenue (£)' if col == 'total_sales' else 'Units Sold'

    top = (df.groupby('description')[col].sum()
             .sort_values(ascending=False).head(n).reset_index())

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(top['description'][::-1], top[col][::-1], color='steelblue')
    ax.set_xlabel(label)
    ax.set_title(f'Top {n} Products by {label}', fontweight='bold')
    plt.tight_layout()

    total = top[col].sum()
    fmt = f'£{total:,.2f}' if col == 'total_sales' else f'{total:,.0f} units'
    answer = f"Top {n} products account for {fmt} combined."
    return {'answer': answer, 'table': top.rename(columns={col: label}), 'chart': _fig_to_base64(fig)}


def _query_sales_trend(df: pd.DataFrame, query: str) -> dict:
    days = _extract_days(query, 30)
    cutoff = df['invoice_date'].max() - pd.Timedelta(days=days)
    recent = df[df['invoice_date'] >= cutoff]

    daily = recent.resample('D', on='invoice_date')['total_sales'].sum().reset_index()
    daily.columns = ['Date', 'Revenue']

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(daily['Date'], daily['Revenue'], color='darkorange', lw=2)
    ax.fill_between(daily['Date'], daily['Revenue'], alpha=0.15, color='darkorange')
    ax.set_title(f'Daily Sales — Last {days} Days', fontweight='bold')
    ax.set_ylabel('Revenue (£)')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'£{x:,.0f}'))
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()

    total = daily['Revenue'].sum()
    avg   = daily['Revenue'].mean()
    answer = f"Last {days} days: Total £{total:,.2f} | Daily average £{avg:,.2f}."
    return {'answer': answer, 'table': daily.head(10), 'chart': _fig_to_base64(fig)}


def _query_inactive_customers(df: pd.DataFrame, query: str) -> dict:
    days = _extract_days(query, 90)
    cutoff = df['invoice_date'].max() - pd.Timedelta(days=days)
    last_purchase = df.groupby('customer_id')['invoice_date'].max().reset_index()
    last_purchase.columns = ['Customer ID', 'Last Purchase']
    inactive = last_purchase[last_purchase['Last Purchase'] < cutoff].copy()
    inactive['Days Inactive'] = (df['invoice_date'].max() - inactive['Last Purchase']).dt.days
    inactive = inactive.sort_values('Days Inactive', ascending=False).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(inactive['Days Inactive'], bins=20, color='#e74c3c', edgecolor='white')
    ax.set_title(f'Inactive Customers — Not bought in {days}+ days', fontweight='bold')
    ax.set_xlabel('Days since last purchase')
    ax.set_ylabel('Number of customers')
    plt.tight_layout()

    answer = f"{len(inactive):,} customers haven't purchased in the last {days} days."
    return {'answer': answer, 'table': inactive.head(15), 'chart': _fig_to_base64(fig)}


def _query_country_sales(df: pd.DataFrame, query: str) -> dict:
    n = _extract_number(query, 10)
    by_country = (df.groupby('country')['total_sales'].sum()
                    .sort_values(ascending=False).head(n).reset_index())
    by_country.columns = ['Country', 'Revenue (£)']

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(by_country['Country'], by_country['Revenue (£)'], color='#3498db')
    ax.set_title(f'Top {n} Countries by Revenue', fontweight='bold')
    ax.set_ylabel('Revenue (£)')
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()

    answer = f"Top country: {by_country.iloc[0]['Country']} with £{by_country.iloc[0]['Revenue (£)']:,.2f}."
    return {'answer': answer, 'table': by_country, 'chart': _fig_to_base64(fig)}


def _query_low_stock(df: pd.DataFrame, query: str) -> dict:
    """Identify products likely running low based on recent velocity."""
    days = _extract_days(query, 7)
    cutoff = df['invoice_date'].max() - pd.Timedelta(days=60)
    recent = df[df['invoice_date'] >= cutoff]

    velocity = (recent.groupby(['stock_code', 'description'])['quantity']
                .sum().reset_index())
    velocity['daily_velocity'] = velocity['quantity'] / 60
    velocity['units_needed_in_period'] = (velocity['daily_velocity'] * days).round(0).astype(int)
    velocity = velocity.sort_values('daily_velocity', ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.barh(velocity['description'][::-1], velocity['units_needed_in_period'][::-1],
            color='#e67e22')
    ax.set_xlabel(f'Estimated units needed in {days} days')
    ax.set_title(f'Products with Highest Demand — Next {days} Days', fontweight='bold')
    plt.tight_layout()

    answer = f"Top {len(velocity)} fastest-moving products shown. These will need restocking soonest."
    return {'answer': answer, 'table': velocity[['description', 'daily_velocity', 'units_needed_in_period']].head(10),
            'chart': _fig_to_base64(fig)}


def _query_monthly_summary(df: pd.DataFrame, query: str) -> dict:
    monthly = (df.resample('ME', on='invoice_date')
                 .agg(revenue=('total_sales', 'sum'),
                      orders=('invoice_no', 'nunique'),
                      customers=('customer_id', 'nunique'))
                 .reset_index())
    monthly.columns = ['Month', 'Revenue (£)', 'Orders', 'Customers']
    monthly['Month'] = monthly['Month'].dt.strftime('%b %Y')

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(monthly['Month'], monthly['Revenue (£)'], color='steelblue')
    ax.set_title('Monthly Revenue Summary', fontweight='bold')
    ax.set_ylabel('Revenue (£)')
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()

    best = monthly.loc[monthly['Revenue (£)'].idxmax()]
    answer = f"Best month: {best['Month']} with £{best['Revenue (£)']:,.2f} revenue."
    return {'answer': answer, 'table': monthly, 'chart': _fig_to_base64(fig)}


# ── Main dispatcher ───────────────────────────────────

PATTERNS = [
    (r'top\s*\d*\s*(product|item|sell)',              _query_top_products),
    (r'(best.sell|highest.rev|most.sold)',             _query_top_products),
    (r'(last|past|recent)\s*\d+\s*day',               _query_sales_trend),
    (r'(trend|daily.sale|revenue.over)',               _query_sales_trend),
    (r"(haven.t bought|inactive|not.purchas|haven.t.order|churn)", _query_inactive_customers),
    (r'(country|region|geographic|where)',             _query_country_sales),
    (r'(stock|run.out|run low|fast.mov|restock)',      _query_low_stock),
    (r'(monthly|month.by.month|by month)',             _query_monthly_summary),
]


def answer_query(query: str, df: pd.DataFrame) -> dict:
    """
    Main entry point. Match user query to the right handler.
    Returns dict with keys: answer (str), table (DataFrame), chart (base64 PNG).
    """
    q = query.lower().strip()

    for pattern, handler in PATTERNS:
        if re.search(pattern, q):
            try:
                result = handler(df, q)
                result['matched'] = True
                return result
            except Exception as e:
                return {
                    'answer': f"I understood your question but hit an error: {e}",
                    'table': None, 'chart': None, 'matched': True
                }

    # No match
    suggestions = [
        "Try: 'Top 10 products by revenue'",
        "Try: 'Sales trend last 30 days'",
        "Try: 'Customers who haven't bought in 60 days'",
        "Try: 'Sales by country'",
        "Try: 'Low stock / fast moving products'",
        "Try: 'Monthly revenue summary'",
    ]
    return {
        'answer': "I didn't understand that query. Here are some things you can ask:",
        'suggestions': suggestions,
        'table': None, 'chart': None, 'matched': False
    }


if __name__ == '__main__':
    df = pd.read_csv('data/cleaned_retail.csv', parse_dates=['invoice_date'])
    result = answer_query("Top 10 products by revenue", df)
    print(result['answer'])
    print(result['table'])
