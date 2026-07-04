# src/data_cleaner.py
# ─────────────────────────────────────────────────────
# Data Cleaning Module
# Handles all preprocessing of the Online Retail II dataset
# ─────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import os


def load_data(filepath: str) -> pd.DataFrame:
    """Load Excel or CSV retail dataset."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext in ['.xlsx', '.xls']:
        df = pd.read_excel(filepath, sheet_name=0)
    else:
        df = pd.read_csv(filepath, encoding='ISO-8859-1')
    print(f"[LOAD] Loaded {len(df):,} rows, {df.shape[1]} columns.")
    return df


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to consistent snake_case names."""
    rename_map = {
        'Invoice': 'invoice_no',
        'InvoiceNo': 'invoice_no',
        'StockCode': 'stock_code',
        'Description': 'description',
        'Quantity': 'quantity',
        'InvoiceDate': 'invoice_date',
        'Price': 'unit_price',
        'UnitPrice': 'unit_price',
        'Customer ID': 'customer_id',
        'CustomerID': 'customer_id',
        'Country': 'country',
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full cleaning pipeline:
    1. Standardise column names
    2. Drop missing customer IDs
    3. Remove cancelled orders
    4. Remove negative / zero quantities and prices
    5. Remove duplicates
    6. Fix data types
    7. Add derived columns
    """
    df = standardise_columns(df)

    original_count = len(df)

    # 1. Drop missing CustomerID
    df.dropna(subset=['customer_id'], inplace=True)
    print(f"[CLEAN] After dropping missing customer_id: {len(df):,} rows")

    # 2. Remove cancellations (InvoiceNo starts with 'C')
    df = df[~df['invoice_no'].astype(str).str.startswith('C')]
    print(f"[CLEAN] After removing cancellations: {len(df):,} rows")

    # 3. Remove bad quantities and prices
    df = df[df['quantity'] > 0]
    df = df[df['unit_price'] > 0]
    print(f"[CLEAN] After removing zero/negative qty & price: {len(df):,} rows")

    # 4. Remove duplicates
    before_dedup = len(df)
    df.drop_duplicates(inplace=True)
    print(f"[CLEAN] Removed {before_dedup - len(df):,} duplicates")

    # 5. Fix types
    df['invoice_date'] = pd.to_datetime(df['invoice_date'])
    df['customer_id'] = df['customer_id'].astype(str)
    df['description'] = df['description'].str.strip().str.title()

    # 6. Derived columns
    df['total_sales'] = df['quantity'] * df['unit_price']
    df['year']        = df['invoice_date'].dt.year
    df['month']       = df['invoice_date'].dt.month
    df['day']         = df['invoice_date'].dt.day
    df['day_of_week'] = df['invoice_date'].dt.day_name()
    df['week']        = df['invoice_date'].dt.isocalendar().week.astype(int)
    df['hour']        = df['invoice_date'].dt.hour
    df['month_year']  = df['invoice_date'].dt.to_period('M').astype(str)

    removed = original_count - len(df)
    print(f"[CLEAN] Total removed: {removed:,} rows ({removed/original_count*100:.1f}%)")
    print(f"[CLEAN] Final dataset: {len(df):,} rows")
    print(f"[CLEAN] Date range: {df['invoice_date'].min().date()} → {df['invoice_date'].max().date()}")
    print(f"[CLEAN] Total revenue: £{df['total_sales'].sum():,.2f}")

    return df.reset_index(drop=True)


def get_summary(df: pd.DataFrame) -> dict:
    """Return a quick summary dictionary of the cleaned dataset."""
    return {
        'total_rows': len(df),
        'unique_customers': df['customer_id'].nunique(),
        'unique_products': df['stock_code'].nunique(),
        'unique_countries': df['country'].nunique(),
        'date_start': str(df['invoice_date'].min().date()),
        'date_end': str(df['invoice_date'].max().date()),
        'total_revenue': round(df['total_sales'].sum(), 2),
        'avg_order_value': round(df.groupby('invoice_no')['total_sales'].sum().mean(), 2),
    }


if __name__ == '__main__':
    df = load_data('data/online_retail_II.xlsx')
    df = clean_data(df)
    print("\nSummary:", get_summary(df))
    df.to_csv('data/cleaned_retail.csv', index=False)
    print("[SAVE] Saved to data/cleaned_retail.csv")
