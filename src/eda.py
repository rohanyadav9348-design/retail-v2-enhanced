# src/eda.py
# ─────────────────────────────────────────────────────
# Exploratory Data Analysis Module
# Generates all key charts and saves to outputs/
# ─────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import os

os.makedirs('outputs', exist_ok=True)
plt.rcParams['figure.dpi'] = 120
plt.rcParams['figure.figsize'] = (12, 5)
sns.set_style("whitegrid")
PALETTE = "muted"


# ── 1. Monthly Revenue Trend ─────────────────────────
def plot_monthly_sales(df: pd.DataFrame):
    monthly = df.resample('ME', on='invoice_date')['total_sales'].sum().reset_index()

    fig, ax = plt.subplots()
    ax.plot(monthly['invoice_date'], monthly['total_sales'],
            marker='o', linewidth=2, color='steelblue', markersize=4)
    ax.fill_between(monthly['invoice_date'], monthly['total_sales'],
                    alpha=0.12, color='steelblue')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    plt.xticks(rotation=45, ha='right')
    ax.set_title('Monthly Sales Revenue Trend', fontsize=14, fontweight='bold')
    ax.set_xlabel('Month')
    ax.set_ylabel('Revenue (£)')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'£{x:,.0f}'))
    plt.tight_layout()
    plt.savefig('outputs/01_monthly_sales_trend.png')
    plt.close()
    print("[EDA] Saved: 01_monthly_sales_trend.png")


# ── 2. Top 10 Products by Revenue ────────────────────
def plot_top_products(df: pd.DataFrame, n: int = 10):
    top = (df.groupby('description')['total_sales']
             .sum()
             .sort_values(ascending=False)
             .head(n)
             .reset_index())

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(top['description'], top['total_sales'],
                   color=sns.color_palette(PALETTE, n))
    ax.invert_yaxis()
    ax.set_title(f'Top {n} Products by Revenue', fontsize=14, fontweight='bold')
    ax.set_xlabel('Revenue (£)')
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'£{x:,.0f}'))
    for bar, val in zip(bars, top['total_sales']):
        ax.text(bar.get_width() + 200, bar.get_y() + bar.get_height()/2,
                f'£{val:,.0f}', va='center', fontsize=9)
    plt.tight_layout()
    plt.savefig('outputs/02_top_products.png')
    plt.close()
    print("[EDA] Saved: 02_top_products.png")


# ── 3. Sales by Day of Week ───────────────────────────
def plot_day_of_week(df: pd.DataFrame):
    order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    day_sales = (df.groupby('day_of_week')['total_sales']
                   .sum()
                   .reindex(order)
                   .reset_index())

    fig, ax = plt.subplots()
    sns.barplot(data=day_sales, x='day_of_week', y='total_sales',
                palette=PALETTE, ax=ax)
    ax.set_title('Sales by Day of Week', fontsize=14, fontweight='bold')
    ax.set_xlabel('Day')
    ax.set_ylabel('Revenue (£)')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'£{x:,.0f}'))
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.savefig('outputs/03_sales_by_day.png')
    plt.close()
    print("[EDA] Saved: 03_sales_by_day.png")


# ── 4. Top 10 Countries by Revenue ───────────────────
def plot_top_countries(df: pd.DataFrame, n: int = 10):
    top = (df.groupby('country')['total_sales']
             .sum()
             .sort_values(ascending=False)
             .head(n)
             .reset_index())

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=top, x='country', y='total_sales',
                palette=PALETTE, ax=ax)
    ax.set_title(f'Top {n} Countries by Revenue', fontsize=14, fontweight='bold')
    ax.set_xlabel('Country')
    ax.set_ylabel('Revenue (£)')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'£{x:,.0f}'))
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.savefig('outputs/04_top_countries.png')
    plt.close()
    print("[EDA] Saved: 04_top_countries.png")


# ── 5. Monthly Sales Heatmap ──────────────────────────
def plot_monthly_heatmap(df: pd.DataFrame):
    pivot = df.pivot_table(index='year', columns='month',
                           values='total_sales', aggfunc='sum')
    month_names = ['Jan','Feb','Mar','Apr','May','Jun',
                   'Jul','Aug','Sep','Oct','Nov','Dec']
    pivot.columns = [month_names[m-1] for m in pivot.columns]

    fig, ax = plt.subplots(figsize=(14, 4))
    sns.heatmap(pivot, annot=True, fmt='.0f', cmap='YlOrRd',
                linewidths=0.5, ax=ax,
                annot_kws={'size': 9})
    ax.set_title('Monthly Revenue Heatmap (£)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Month')
    ax.set_ylabel('Year')
    plt.tight_layout()
    plt.savefig('outputs/05_monthly_heatmap.png')
    plt.close()
    print("[EDA] Saved: 05_monthly_heatmap.png")


# ── 6. Revenue Distribution (histogram) ──────────────
def plot_revenue_distribution(df: pd.DataFrame):
    order_rev = df.groupby('invoice_no')['total_sales'].sum()
    order_rev = order_rev[order_rev < order_rev.quantile(0.99)]  # trim outliers

    fig, ax = plt.subplots()
    ax.hist(order_rev, bins=60, color='steelblue', edgecolor='white', alpha=0.8)
    ax.set_title('Order Value Distribution', fontsize=14, fontweight='bold')
    ax.set_xlabel('Order Value (£)')
    ax.set_ylabel('Number of Orders')
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'£{x:,.0f}'))
    plt.tight_layout()
    plt.savefig('outputs/06_order_value_dist.png')
    plt.close()
    print("[EDA] Saved: 06_order_value_dist.png")


# ── 7. Customer Purchase Frequency ───────────────────
def plot_customer_frequency(df: pd.DataFrame):
    cust_freq = df.groupby('customer_id')['invoice_no'].nunique()
    cust_freq = cust_freq[cust_freq <= cust_freq.quantile(0.95)]

    fig, ax = plt.subplots()
    ax.hist(cust_freq, bins=40, color='coral', edgecolor='white', alpha=0.85)
    ax.set_title('Customer Purchase Frequency', fontsize=14, fontweight='bold')
    ax.set_xlabel('Number of Orders per Customer')
    ax.set_ylabel('Number of Customers')
    plt.tight_layout()
    plt.savefig('outputs/07_customer_frequency.png')
    plt.close()
    print("[EDA] Saved: 07_customer_frequency.png")


def run_full_eda(df: pd.DataFrame):
    """Run all EDA charts in sequence."""
    print("\n[EDA] Starting full exploratory analysis...")
    plot_monthly_sales(df)
    plot_top_products(df)
    plot_day_of_week(df)
    plot_top_countries(df)
    plot_monthly_heatmap(df)
    plot_revenue_distribution(df)
    plot_customer_frequency(df)
    print("[EDA] All charts saved to outputs/")


if __name__ == '__main__':
    df = pd.read_csv('data/cleaned_retail.csv', parse_dates=['invoice_date'])
    run_full_eda(df)
