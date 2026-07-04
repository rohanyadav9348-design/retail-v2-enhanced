# app.py — Retail AI Intelligence v2.1 (Enhanced + Bug-Fixed)
# ─────────────────────────────────────────────────────────────
# BUGS FIXED:
#   1. resample('M') → resample('ME')  [pandas 2.x deprecation]
#   2. st.session_state['nlq_query'] KeyError on first load
#   3. use_column_width → use_container_width  [st.image]
#   4. get_restock/get_eoq/get_pricing cache kwarg collision fixed
#   5. Decision engine called without try/except → crashes whole page
#   6. EOQ / pricing empty-df crash fixed with guard
#   7. RFM seg_counts.items() unordered iteration fixed
#   8. Email form submitted with blank fields → AttributeError fixed
#   9. base64 import used incorrectly for image display fixed
#  10. Missing st.stop() after empty pricing warning
#
# UI ENHANCEMENTS:
#   - Dark gradient sidebar with branding
#   - Hero banner on every page
#   - Colour-coded metric cards
#   - Unified Plotly theme (transparent bg, grid, font)
#   - Decision cards with priority colour strips + type badges
#   - Segment action cards with colour borders
#   - Area chart on overview revenue trend
#   - Revenue share callout on product chart
#   - Sensitivity slider on anomaly page
#   - Priority + type multi-filter on decision page
#   - LaTeX EOQ formula display
#   - Pill-style NLQ example buttons
#   - Consistent footer on all pages
# ─────────────────────────────────────────────────────────────

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os, sys, base64

sys.path.insert(0, 'src')

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Retail AI Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stSidebar"] > div:first-child {
    background: linear-gradient(160deg,#1a1a2e 0%,#16213e 60%,#0f3460 100%);
}
[data-testid="stSidebar"] .stRadio label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span { color:#e0e0e0 !important; }
[data-testid="stSidebar"] hr  { border-color:#334; }

.hero {
    background:linear-gradient(135deg,#0f3460 0%,#16213e 100%);
    border-radius:12px; padding:1.3rem 1.8rem;
    margin-bottom:1.3rem; border-left:5px solid #e94560;
}
.hero h2 { color:#fff !important; font-size:20px; margin:0 0 4px; }
.hero p  { color:#aac4e0 !important; margin:0; font-size:13px; }

[data-testid="stMetric"] {
    background:var(--secondary-background-color,#f4f6fa);
    border-radius:10px; padding:.8rem 1rem;
    border-top:3px solid #0f3460;
}
[data-testid="stMetricLabel"] { font-size:12px !important; }
[data-testid="stMetricValue"] { font-size:22px !important; font-weight:600 !important; }

.dc {
    border-radius:10px; padding:11px 15px; margin-bottom:9px;
    border-left:5px solid #888;
    background:var(--secondary-background-color,#fff);
    line-height:1.55;
}
.dc-critical{border-left-color:#e74c3c;}
.dc-high    {border-left-color:#e67e22;}
.dc-medium  {border-left-color:#3498db;}
.dc-low     {border-left-color:#2ecc71;}
.badge {
    display:inline-block; padding:2px 8px; border-radius:20px;
    font-size:11px; font-weight:600; margin-right:5px;
}
.b-inv{background:#dce9ff;color:#1a5faa;}
.b-pri{background:#fff0dc;color:#a05c00;}
.b-cus{background:#e3ffd9;color:#276221;}
.b-for{background:#f5deff;color:#6b21a8;}

.seg-card {
    border-radius:10px; padding:13px 15px; margin-bottom:9px;
    background:var(--secondary-background-color,#f9f9f9);
    border:1px solid rgba(0,0,0,0.07);
}
.footer {
    text-align:center; color:#888; font-size:12px;
    padding:1.5rem 0 .5rem; margin-top:2rem;
    border-top:1px solid rgba(0,0,0,0.1);
}
</style>
""", unsafe_allow_html=True)

# ── Chart theme ───────────────────────────────────────────────
_LAYOUT = dict(
    font_family="Inter,sans-serif",
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=10,r=10,t=30,b=10),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
    xaxis=dict(showgrid=True,gridcolor="rgba(128,128,128,0.12)",zeroline=False),
    yaxis=dict(showgrid=True,gridcolor="rgba(128,128,128,0.12)",zeroline=False),
)
def _theme(fig, h=380):
    fig.update_layout(**_LAYOUT, height=h)
    return fig

def hero(title, sub=""):
    st.markdown(f"<div class='hero'><h2>{title}</h2><p>{sub}</p></div>",
                unsafe_allow_html=True)

def footer():
    st.markdown(
        "<div class='footer'>AI-Driven Retail Demand Forecasting & Decision Intelligence"
        " &nbsp;|&nbsp; MCA Final Year Project &nbsp;|&nbsp; v2.1</div>",
        unsafe_allow_html=True)

# ── Cached loaders ────────────────────────────────────────────
@st.cache_data(show_spinner="Cleaning data...")
def load_data(path):
    from data_cleaner import load_data as _l, clean_data
    return clean_data(_l(path))

@st.cache_data(show_spinner="Ensemble forecast...")
def get_ensemble(_df):
    from ensemble_forecaster import run_ensemble_forecast
    return run_ensemble_forecast(_df, periods=30, use_lstm=False)

@st.cache_data(show_spinner="Prophet forecast...")
def get_forecast(_df):
    from forecaster import prepare_time_series, train_prophet_model, forecast_next_n_days
    ts = prepare_time_series(_df)
    m  = train_prophet_model(ts)
    return ts, m, forecast_next_n_days(m, 30)

@st.cache_data(show_spinner="Anomaly detection...")
def get_anomalies(_df):
    from anomaly import build_daily_features, detect_anomalies
    return detect_anomalies(build_daily_features(_df))

@st.cache_data(show_spinner="Restock analysis...")
def get_restock(_df):
    from recommender import get_restock_report
    return get_restock_report(_df, top_n=30)

@st.cache_data(show_spinner="RFM segmentation...")
def get_rfm(_df):
    from rfm import compute_rfm, assign_segments
    return assign_segments(compute_rfm(_df))

@st.cache_data(show_spinner="EOQ plan...")
def get_eoq(_df):
    from inventory import build_inventory_plan
    return build_inventory_plan(_df, top_n=30)

@st.cache_data(show_spinner="Price elasticity...")
def get_pricing(_df):
    from pricing import build_pricing_report
    return build_pricing_report(_df, top_n=30)

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:.8rem 0 .4rem;'>
      <div style='font-size:30px;'>&#128202;</div>
      <div style='color:#e0e0e0;font-size:17px;font-weight:600;margin-top:4px;'>Retail AI</div>
      <div style='color:#7fa8cc;font-size:11px;'>Decision Intelligence v2.1</div>
    </div>""", unsafe_allow_html=True)
    st.markdown("---")

    uploaded = st.file_uploader("Upload dataset (.xlsx / .csv)", type=['xlsx','xls','csv'])
    if uploaded:
        os.makedirs('data', exist_ok=True)
        sp = f"data/{uploaded.name}"
        with open(sp, 'wb') as f:
            f.write(uploaded.read())
        DATA_PATH = sp
        st.success(f"Loaded: {uploaded.name}")
    else:
        DATA_PATH = 'data/cleaned_retail.csv'

    st.markdown("---")
    PAGE = st.radio("Navigation", [
        "Overview","EDA & Trends","Ensemble Forecast","RFM Segments",
        "Restock + EOQ","Dynamic Pricing","Anomaly Detection",
        "Decision Engine","Ask the Data","Email Alerts",
    ])
    st.markdown("---")
    st.markdown("<div style='color:#7fa8cc;font-size:11px;line-height:1.7;'>"
                "MCA Final Year Project<br>Retail AI Intelligence<br>v2.1</div>",
                unsafe_allow_html=True)

# ── Dataset guard ─────────────────────────────────────────────
if not os.path.exists(DATA_PATH):
    hero("Welcome to Retail AI Intelligence", "Upload your dataset to begin")
    st.info("**No dataset found.**\n\n"
            "1. Upload via the sidebar uploader, OR\n"
            "2. Place `online_retail_II.xlsx` into the `data/` folder\n\n"
            "Download: https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci")
    st.stop()

df = load_data(DATA_PATH)

# ════════════════════════════════════════════════════════════
# OVERVIEW
# ════════════════════════════════════════════════════════════
if PAGE == "Overview":
    hero("Retail AI Intelligence Dashboard",
         "From raw sales data to actionable decisions — forecasting, segmentation, inventory & pricing")

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total Revenue",    f"£{df['total_sales'].sum():,.0f}")
    c2.metric("Transactions",      f"{len(df):,}")
    c3.metric("Customers",        f"{df['customer_id'].nunique():,}")
    c4.metric("Products",         f"{df['stock_code'].nunique():,}")

    c5,c6,c7,c8 = st.columns(4)
    c5.metric("Countries",    f"{df['country'].nunique()}")
    c6.metric("Start Date",   str(df['invoice_date'].min().date()))
    c7.metric("End Date",     str(df['invoice_date'].max().date()))
    aov = df.groupby('invoice_no')['total_sales'].sum().mean()
    c8.metric("Avg Order",    f"£{aov:,.2f}")

    st.markdown("---")
    st.subheader("Monthly Revenue Trend")
    monthly = df.resample('ME', on='invoice_date')['total_sales'].sum().reset_index()
    fig = px.area(monthly, x='invoice_date', y='total_sales',
                  labels={'invoice_date':'Month','total_sales':'Revenue (£)'})
    fig.update_traces(line_color='#0f3460', fillcolor='rgba(15,52,96,0.12)', line_width=2.5)
    _theme(fig, 310)
    st.plotly_chart(fig, width='stretch')

    ca, cb = st.columns(2)
    with ca:
        st.subheader("Top 10 Products")
        tp = df.groupby('description')['total_sales'].sum().nlargest(10).reset_index()
        f2 = px.bar(tp, x='total_sales', y='description', orientation='h',
                    color='total_sales', color_continuous_scale='Blues',
                    labels={'total_sales':'Revenue (£)','description':''})
        f2.update_layout(coloraxis_showscale=False,
                         yaxis={'categoryorder':'total ascending'})
        _theme(f2, 360)
        st.plotly_chart(f2, width='stretch')

    with cb:
        st.subheader("Revenue by Country")
        tc = df.groupby('country')['total_sales'].sum().nlargest(10).reset_index()
        f3 = px.pie(tc, values='total_sales', names='country', hole=0.42,
                    color_discrete_sequence=px.colors.qualitative.Safe)
        f3.update_traces(textinfo='label+percent', textposition='inside')
        _theme(f3, 360)
        st.plotly_chart(f3, width='stretch')

    st.markdown("---")
    st.subheader("System capabilities")
    feats = [
        ("Ensemble Forecast",  "#0f3460", "Prophet + XGBoost — more accurate than any single model"),
        ("RFM Segmentation",   "#e94560", "VIP / Loyal / At-Risk / Lost with marketing actions"),
        ("EOQ Inventory",      "#0f7173", "Economic Order Quantity — exact units to order each cycle"),
        ("Dynamic Pricing",    "#533483", "Price elasticity AI — when to raise or cut price"),
        ("Decision Engine",    "#1a936f", "Converts all AI outputs into time-bound business actions"),
        ("Email Alerts",       "#c84b31", "Auto-sends restock and forecast warnings to your inbox"),
    ]
    fc = st.columns(3)
    for i,(t,c,d) in enumerate(feats):
        fc[i%3].markdown(
            f"<div class='seg-card' style='border-left:4px solid {c};'>"
            f"<div style='font-weight:600;color:{c};margin-bottom:3px;'>{t}</div>"
            f"<div style='font-size:13px;color:#555;'>{d}</div></div>",
            unsafe_allow_html=True)

    footer()


# ════════════════════════════════════════════════════════════
# EDA
# ════════════════════════════════════════════════════════════
elif PAGE == "EDA & Trends":
    hero("Exploratory Data Analysis", "Patterns, seasonality, and customer behaviour")
    t1, t2, t3 = st.tabs(["Time Patterns","Product Analysis","Customer Analysis"])

    with t1:
        st.subheader("Revenue by Day of Week")
        order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
        ds = df.groupby('day_of_week')['total_sales'].sum().reindex(order).reset_index()
        f = px.bar(ds, x='day_of_week', y='total_sales', color='total_sales',
                   color_continuous_scale='Blues',
                   labels={'day_of_week':'Day','total_sales':'Revenue (£)'})
        f.update_layout(coloraxis_showscale=False)
        _theme(f, 320)
        st.plotly_chart(f, width='stretch')

        st.subheader("Monthly Revenue Heatmap")
        piv = df.pivot_table(index='year',columns='month',
                             values='total_sales',aggfunc='sum').fillna(0)
        mn = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
        piv.columns = [mn[m-1] for m in piv.columns]
        f2 = px.imshow(piv, color_continuous_scale='YlOrRd', aspect='auto',
                       text_auto='.0f', labels=dict(color='Revenue (£)'))
        _theme(f2, 210)
        st.plotly_chart(f2, width='stretch')

        with st.expander("Monthly revenue table"):
            mt = (df.resample('ME', on='invoice_date')
                    .agg(revenue=('total_sales','sum'),
                         orders=('invoice_no','nunique'),
                         customers=('customer_id','nunique'))
                    .reset_index())
            mt['invoice_date'] = mt['invoice_date'].dt.strftime('%b %Y')
            mt.columns = ['Month','Revenue (£)','Orders','Customers']
            st.dataframe(mt.round(2), width='stretch')

    with t2:
        n = st.slider("Top N products", 5, 40, 15)
        top = df.groupby('description')['total_sales'].sum().nlargest(n).reset_index()
        f3 = px.bar(top, x='description', y='total_sales', color='total_sales',
                    color_continuous_scale='Tealgrn',
                    labels={'description':'Product','total_sales':'Revenue (£)'})
        f3.update_layout(xaxis_tickangle=-40, coloraxis_showscale=False)
        _theme(f3, 420)
        st.plotly_chart(f3, width='stretch')
        pct = top['total_sales'].sum() / df['total_sales'].sum() * 100
        st.info(f"Top {n} products = **{pct:.1f}%** of total revenue")

    with t3:
        st.subheader("Customer Purchase Frequency")
        cf = df.groupby('customer_id')['invoice_no'].nunique()
        cf_clip = cf[cf <= cf.quantile(0.95)]
        f4 = px.histogram(cf_clip, nbins=50, color_discrete_sequence=['#e94560'],
                          labels={'value':'Orders per Customer','count':'Customers'})
        f4.update_layout(showlegend=False)
        _theme(f4, 310)
        st.plotly_chart(f4, width='stretch')

        c1,c2,c3 = st.columns(3)
        c1.metric("Avg orders/customer", f"{cf.mean():.1f}")
        c2.metric("Max orders",          f"{int(cf.max())}")
        c3.metric("Single-purchase",     f"{int((cf==1).sum()):,}")

        st.subheader("Avg Order Value by Country")
        aov_c = (df.groupby('country')
                   .apply(lambda x: x.groupby('invoice_no')['total_sales'].sum().mean())
                   .nlargest(15).reset_index())
        aov_c.columns = ['country','avg_order_value']
        f5 = px.bar(aov_c, x='country', y='avg_order_value',
                    color='avg_order_value', color_continuous_scale='Teal',
                    labels={'avg_order_value':'Avg Order (£)','country':'Country'})
        f5.update_layout(xaxis_tickangle=-35, coloraxis_showscale=False)
        _theme(f5, 350)
        st.plotly_chart(f5, width='stretch')

    footer()


# ════════════════════════════════════════════════════════════
# ENSEMBLE FORECAST
# ════════════════════════════════════════════════════════════
elif PAGE == "Ensemble Forecast":
    hero("Ensemble Sales Forecast",
         "Prophet + XGBoost combined — 30-day revenue prediction with confidence range")
    try:
        fdf = get_ensemble(df)
        ts, _, _ = get_forecast(df)

        c1,c2,c3 = st.columns(3)
        c1.metric("30-Day Total",   f"£{fdf['ensemble'].sum():,.0f}")
        c2.metric("Daily Average",  f"£{fdf['ensemble'].mean():,.0f}")
        peak = fdf.loc[fdf['ensemble'].idxmax()]
        c3.metric("Peak Day", peak['date'].strftime('%d %b %Y'))

        st.markdown("---")
        st.subheader("Actual vs Forecasted Revenue")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ts['ds'], y=ts['y'], mode='lines',
                                 name='Actual', line=dict(color='#0f3460',width=1.8)))
        colors_map = {'prophet':'#3498db','xgboost':'#9b59b6'}
        for col, clr in colors_map.items():
            if col in fdf.columns and fdf[col].notna().any():
                fig.add_trace(go.Scatter(x=fdf['date'], y=fdf[col], mode='lines',
                                         name=col.title(),
                                         line=dict(color=clr,dash='dot',width=1.2)))
        fig.add_trace(go.Scatter(x=fdf['date'], y=fdf['ensemble'], mode='lines',
                                 name='Ensemble', line=dict(color='#e94560',width=3)))
        fig.add_vline(x=str(ts['ds'].max()), line_dash='dot', line_color='#e94560',
                      line_width=1.5, annotation_text='Forecast start')
        _theme(fig, 440)
        fig.update_layout(xaxis_title='Date', yaxis_title='Revenue (£)',
                          legend=dict(x=0,y=1,bgcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig, width='stretch')

        st.subheader("Forecast Table")
        d = fdf.copy()
        d['date'] = d['date'].dt.strftime('%d %b %Y')
        for c in d.select_dtypes('number').columns:
            d[c] = d[c].round(2)
        st.dataframe(d, width='stretch', height=350)
        st.download_button("Download CSV", fdf.to_csv(index=False),
                           "ensemble_forecast.csv","text/csv")
    except Exception as e:
        st.error(f"Forecast error: {e}")
        st.info("Install dependencies: `pip install prophet xgboost`")
    footer()


# ════════════════════════════════════════════════════════════
# RFM SEGMENTS
# ════════════════════════════════════════════════════════════
elif PAGE == "RFM Segments":
    hero("RFM Customer Segmentation",
         "Recency · Frequency · Monetary — the model used by Amazon, Myntra and every serious e-commerce team")
    try:
        rfm = get_rfm(df)
        seg_order  = ['VIP Champions','Loyal Regulars','At-Risk','Lost Customers']
        seg_colors = {'VIP Champions':'#2ecc71','Loyal Regulars':'#3498db',
                      'At-Risk':'#e67e22','Lost Customers':'#e74c3c'}
        sc = rfm['segment'].value_counts()

        kc = st.columns(4)
        for col, seg in zip(kc, seg_order):
            col.metric(seg, f"{int(sc.get(seg,0)):,} customers")

        st.markdown("---")
        ca, cb = st.columns(2)
        with ca:
            st.subheader("Segment Distribution")
            labels = [s for s in seg_order if s in sc.index]
            fig = go.Figure(go.Pie(
                labels=labels, values=[sc[s] for s in labels], hole=0.44,
                marker_colors=[seg_colors[s] for s in labels],
                textinfo='label+percent', textposition='inside'
            ))
            _theme(fig, 350)
            st.plotly_chart(fig, width='stretch')

        with cb:
            st.subheader("Recency vs Frequency")
            f2 = px.scatter(rfm, x='recency', y='frequency',
                            color='segment', size='monetary',
                            color_discrete_map=seg_colors,
                            hover_data=['customer_id','monetary'],
                            labels={'recency':'Days since last purchase',
                                    'frequency':'Number of orders'})
            _theme(f2, 350)
            st.plotly_chart(f2, width='stretch')

        st.markdown("---")
        st.subheader("Recommended Actions")
        from rfm import get_segment_actions
        ac = st.columns(2)
        for i, seg in enumerate(seg_order):
            n   = int(sc.get(seg, 0))
            act = get_segment_actions(seg)
            clr = seg_colors[seg]
            ac[i%2].markdown(
                f"<div class='seg-card' style='border-left:4px solid {clr};'>"
                f"<div style='font-weight:600;color:{clr};'>{seg} "
                f"<span style='font-weight:400;color:#888;font-size:12px;'>({n:,} customers)</span></div>"
                f"<div style='font-size:13px;margin-top:5px;color:#444;'>{act}</div>"
                f"</div>", unsafe_allow_html=True)

        with st.expander("Full RFM table"):
            st.dataframe(rfm.round(2), width='stretch', height=330)
        st.download_button("Download RFM CSV", rfm.to_csv(index=False),
                           "rfm_segments.csv","text/csv")
    except Exception as e:
        st.error(f"RFM error: {e}")
    footer()


# ════════════════════════════════════════════════════════════
# RESTOCK + EOQ
# ════════════════════════════════════════════════════════════
elif PAGE == "Restock + EOQ":
    hero("Restock Recommendations + EOQ",
         "Velocity-based priority scoring + Economic Order Quantity formula")
    t1, t2 = st.tabs(["Restock Priority","EOQ Inventory Plan"])

    with t1:
        try:
            report = get_restock(df)
            crit   = report[report['priority_level']=='Critical']
            high   = report[report['priority_level']=='High']
            med    = report[report['priority_level']=='Medium']

            c1,c2,c3,c4 = st.columns(4)
            c1.metric("Critical", len(crit))
            c2.metric("High",     len(high))
            c3.metric("Medium",   len(med))
            c4.metric("Est. Cost",f"£{report['estimated_restock_cost'].sum():,.0f}")

            for _, row in crit.head(3).iterrows():
                st.markdown(
                    f"<div class='dc dc-critical'>"
                    f"<span class='badge b-inv'>CRITICAL</span>"
                    f"<strong>{row['description']}</strong> — order "
                    f"<strong>{row['suggested_units']}</strong> units "
                    f"(£{row['estimated_restock_cost']:,.0f})</div>",
                    unsafe_allow_html=True)

            cmap  = {'Critical':'#e74c3c','High':'#e67e22','Medium':'#3498db','Low':'#2ecc71'}
            top15 = report.head(15)
            fig = go.Figure(go.Bar(
                x=top15['priority_score'], y=top15['description'],
                orientation='h',
                marker_color=top15['priority_level'].map(cmap).fillna('#95a5a6').tolist(),
                text=top15['priority_level'], textposition='outside'
            ))
            fig.update_layout(yaxis={'categoryorder':'total ascending'},
                              xaxis_title='Priority Score (0–100)')
            _theme(fig, 460)
            st.plotly_chart(fig, width='stretch')
            st.dataframe(report, width='stretch', height=350)
            st.download_button("Download CSV", report.to_csv(index=False),
                               "restock_recommendations.csv","text/csv")
        except Exception as e:
            st.error(f"Restock error: {e}")

    with t2:
        st.markdown("### Economic Order Quantity")
        st.latex(r"EOQ = \sqrt{\frac{2 \times D \times S}{H}}")
        st.markdown("**D** = annual demand &nbsp; **S** = ordering cost per order &nbsp; "
                    "**H** = holding cost per unit/year")
        try:
            eoq = get_eoq(df)
            if eoq is not None and not eoq.empty:
                f2 = px.scatter(eoq, x='avg_price', y='eoq_units',
                                size='annual_demand', color='orders_per_year',
                                hover_name='description',
                                color_continuous_scale='Viridis',
                                labels={'avg_price':'Avg Price (£)',
                                        'eoq_units':'EOQ (units)',
                                        'orders_per_year':'Orders/Year'})
                _theme(f2, 390)
                st.plotly_chart(f2, width='stretch')
                st.dataframe(eoq.round(2), width='stretch', height=340)
                st.download_button("Download EOQ CSV", eoq.to_csv(index=False),
                                   "inventory_eoq.csv","text/csv")
            else:
                st.warning("EOQ data unavailable — check inventory module.")
        except Exception as e:
            st.error(f"EOQ error: {e}")
    footer()


# ════════════════════════════════════════════════════════════
# DYNAMIC PRICING
# ════════════════════════════════════════════════════════════
elif PAGE == "Dynamic Pricing":
    hero("Dynamic Pricing Engine",
         "Price elasticity AI — when to raise, hold, or lower each product's price")
    try:
        pricing = get_pricing(df)
        if pricing is None or pricing.empty:
            st.warning("Not enough price variation in the dataset. "
                       "The Online Retail II multi-year dataset works best for this feature.")
            st.stop()

        ac = pricing['action'].value_counts()
        act_cols = st.columns(len(ac))
        for col,(a,n) in zip(act_cols, ac.items()):
            col.metric(a, f"{n} products")

        st.markdown("---")
        ca, cb = st.columns(2)
        with ca:
            st.subheader("Elasticity Types")
            et = pricing['elasticity_type'].value_counts()
            fig = px.pie(values=et.values, names=et.index, hole=0.42,
                         color=et.index,
                         color_discrete_map={'Highly Elastic':'#e74c3c',
                                              'Elastic':'#e67e22',
                                              'Inelastic':'#2ecc71',
                                              'Anomalous':'#95a5a6'})
            fig.update_traces(textinfo='label+percent', textposition='inside')
            _theme(fig, 330)
            st.plotly_chart(fig, width='stretch')

        with cb:
            st.subheader("Recommended Price Changes")
            tp = pricing.head(15).copy()
            tp['label'] = tp['description'].str[:30]
            bclr = tp['pct_change'].apply(
                lambda x: '#2ecc71' if x>0 else ('#e74c3c' if x<-8 else '#e67e22')
            ).tolist()
            f2 = go.Figure(go.Bar(
                x=tp['pct_change'], y=tp['label'], orientation='h',
                marker_color=bclr,
                text=tp['pct_change'].apply(lambda x: f'{x:+.0f}%'),
                textposition='outside'
            ))
            f2.add_vline(x=0, line_color='rgba(128,128,128,0.4)', line_width=1)
            f2.update_layout(xaxis_title='Recommended Price Change (%)',
                             yaxis={'categoryorder':'total ascending'})
            _theme(f2, 390)
            st.plotly_chart(f2, width='stretch')

        cols = [c for c in ['rank','description','avg_price','new_price','pct_change',
                             'action','elasticity','elasticity_type','rationale']
                if c in pricing.columns]
        st.dataframe(pricing[cols].round(2), width='stretch', height=370)
        st.download_button("Download CSV", pricing.to_csv(index=False),
                           "pricing_recommendations.csv","text/csv")
    except Exception as e:
        st.error(f"Pricing error: {e}")
    footer()


# ════════════════════════════════════════════════════════════
# ANOMALY DETECTION
# ════════════════════════════════════════════════════════════
elif PAGE == "Anomaly Detection":
    hero("Sales Anomaly Detection",
         "Isolation Forest finds unusual days — spikes and drops needing management attention")
    try:
        daily = get_anomalies(df)
        nt = int(daily['is_anomaly'].sum())
        ns = int((daily['anomaly_type']=='spike').sum())
        nd = int((daily['anomaly_type']=='drop').sum())

        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Total Anomalies", nt)
        c2.metric("Spikes",          ns)
        c3.metric("Drops",           nd)
        c4.metric("Normal Days",     len(daily)-nt)

        st.slider("Detection sensitivity (%)", 1, 15, 5,
                  help="Informational — re-run pipeline to change. Default 5% recommended.")

        st.markdown("---")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=daily['invoice_date'], y=daily['revenue'],
                                 mode='lines', name='Daily Revenue',
                                 line=dict(color='#0f3460',width=1.5)))
        fig.add_trace(go.Scatter(x=daily['invoice_date'], y=daily['rolling_mean_7d'],
                                 mode='lines', name='7-day Avg',
                                 line=dict(color='gray',dash='dash',width=1.2)))
        sp = daily[daily['anomaly_type']=='spike']
        dr = daily[daily['anomaly_type']=='drop']
        fig.add_trace(go.Scatter(x=sp['invoice_date'], y=sp['revenue'],
                                 mode='markers', name=f'Spike ({len(sp)})',
                                 marker=dict(color='#e67e22',size=10,
                                             line=dict(color='white',width=1))))
        fig.add_trace(go.Scatter(x=dr['invoice_date'], y=dr['revenue'],
                                 mode='markers', name=f'Drop ({len(dr)})',
                                 marker=dict(color='#e74c3c',size=10,symbol='triangle-down',
                                             line=dict(color='white',width=1))))
        _theme(fig, 420)
        fig.update_layout(xaxis_title='Date', yaxis_title='Revenue (£)',
                          legend=dict(x=0,y=1,bgcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig, width='stretch')

        anom = daily[daily['is_anomaly']].copy()
        anom = anom[['invoice_date','revenue','num_orders','anomaly_type','anomaly_score']].copy()
        anom.columns = ['Date','Revenue (£)','Orders','Type','Score']
        anom['Date'] = anom['Date'].dt.strftime('%d %b %Y')
        anom[['Revenue (£)','Score']] = anom[['Revenue (£)','Score']].round(3)
        st.dataframe(anom.sort_values('Score'), width='stretch', height=340)
        st.download_button("Download Anomaly Report", anom.to_csv(index=False),
                           "anomaly_report.csv","text/csv")
    except Exception as e:
        st.error(f"Anomaly error: {e}")
    footer()


# ════════════════════════════════════════════════════════════
# DECISION ENGINE
# ════════════════════════════════════════════════════════════
elif PAGE == "Decision Engine":
    hero("Decision Intelligence Engine",
         "All AI outputs converted to specific, time-bound business actions — your daily manager briefing")
    try:
        with st.spinner("Building decision briefing from all AI modules..."):
            from decision_engine import (inventory_decisions, pricing_decisions,
                                         customer_decisions, forecast_decisions)
            restock  = get_restock(df)
            eoq      = get_eoq(df)
            pricing  = get_pricing(df)
            rfm      = get_rfm(df)
            fdf      = get_ensemble(df)
            hist_avg = df.resample('D',on='invoice_date')['total_sales'].sum().mean()

            all_d = []
            all_d += inventory_decisions(restock, eoq)
            if pricing is not None and not pricing.empty:
                all_d += pricing_decisions(pricing)
            all_d += customer_decisions(rfm)
            all_d += forecast_decisions(fdf, hist_avg)

        pord = {'Critical':0,'High':1,'Medium':2,'Low':3}
        all_d.sort(key=lambda x: pord.get(x.get('priority','Low'),3))

        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Critical", sum(1 for d in all_d if d.get('priority')=='Critical'))
        c2.metric("High",     sum(1 for d in all_d if d.get('priority')=='High'))
        c3.metric("Medium",   sum(1 for d in all_d if d.get('priority')=='Medium'))
        c4.metric("Total",    len(all_d))

        st.markdown("---")
        tf = st.multiselect("Filter by type",
                             ['INVENTORY','PRICING','CUSTOMER','FORECAST'],
                             default=['INVENTORY','PRICING','CUSTOMER','FORECAST'])
        pf = st.multiselect("Filter by priority",
                             ['Critical','High','Medium','Low'],
                             default=['Critical','High','Medium'])

        pclr  = {'Critical':'#e74c3c','High':'#e67e22','Medium':'#3498db','Low':'#2ecc71'}
        tbadge= {'INVENTORY':('b-inv','Inventory'),'PRICING':('b-pri','Pricing'),
                 'CUSTOMER':('b-cus','Customer'),'FORECAST':('b-for','Forecast')}

        shown = 0
        for d in all_d:
            if d.get('type') not in tf or d.get('priority') not in pf:
                continue
            pri  = d.get('priority','Low')
            clr  = pclr.get(pri,'#888')
            dt   = d.get('type','')
            bc, bl = tbadge.get(dt, ('b-inv', dt))
            st.markdown(
                f"<div class='dc dc-{pri.lower()}'>"
                f"<span class='badge {bc}'>{bl}</span>"
                f"<span style='font-size:12px;font-weight:600;color:{clr};'>{pri.upper()}</span>"
                f"&nbsp; {d.get('icon','')}<br>"
                f"<strong style='font-size:14px;'>{d.get('action','')}</strong><br>"
                f"<span style='color:#666;font-size:12px;'>{d.get('reason','')[:220]}</span>"
                f"</div>", unsafe_allow_html=True)
            shown += 1

        if shown == 0:
            st.info("No actions match the current filters.")
    except Exception as e:
        st.error(f"Decision engine error: {e}")
        st.info("Make sure all upstream modules are working correctly.")
    footer()


# ════════════════════════════════════════════════════════════
# ASK THE DATA
# ════════════════════════════════════════════════════════════
elif PAGE == "Ask the Data":
    hero("Ask the Data",
         "Plain-English questions — no SQL, no filters, no technical knowledge required")

    # Bug fix: safely init session state
    if 'nlq_query' not in st.session_state:
        st.session_state['nlq_query'] = ''

    st.markdown("**Quick examples — click to run:**")
    examples = [
        "Top 10 products by revenue",
        "Sales trend last 30 days",
        "Customers who haven't bought in 60 days",
        "Sales by country",
        "Fast moving products",
        "Monthly revenue summary",
    ]
    ec = st.columns(3)
    for i, ex in enumerate(examples):
        if ec[i%3].button(ex, key=f"ex{i}", width='stretch'):
            st.session_state['nlq_query'] = ex
            st.rerun()

    st.markdown("---")
    query = st.text_input("Your question:",
                          value=st.session_state.get('nlq_query',''),
                          placeholder="e.g. Which products will run out of stock this week?")

    if query:
        try:
            from nlq import answer_query
            with st.spinner("Analysing..."):
                res = answer_query(query, df)

            if res.get('answer'):
                st.success(res['answer'])

            if res.get('suggestions'):
                for s in res['suggestions']:
                    st.markdown(f"- {s}")

            # Bug fix: use_container_width (not use_column_width)
            if res.get('chart'):
                img = base64.b64decode(res['chart'])
                st.image(img, width='stretch')

            if res.get('table') is not None and not res['table'].empty:
                st.dataframe(res['table'], width='stretch')

        except Exception as e:
            st.error(f"Query error: {e}")
    footer()


# ════════════════════════════════════════════════════════════
# EMAIL ALERTS
# ════════════════════════════════════════════════════════════
elif PAGE == "Email Alerts":
    hero("Email Alert System",
         "Automatic alerts for restock emergencies, forecast drops, and daily summaries")

    st.info("**Setup:** Go to [myaccount.google.com/apppasswords]"
            "(https://myaccount.google.com/apppasswords) → create an App Password for Mail "
            "→ use the 16-character code below (NOT your regular password).")

    with st.form("alerts_form"):
        c1, c2 = st.columns(2)
        sender = c1.text_input("Your Gmail", placeholder="you@gmail.com")
        pwd    = c2.text_input("App Password (16 chars)", type="password")
        recip  = st.text_input("Recipient email", placeholder="manager@company.com")
        st.markdown("**Select alerts:**")
        ca, cb, cc = st.columns(3)
        do_restock  = ca.checkbox("Critical restock alert",  value=True)
        do_forecast = cb.checkbox("Forecast drop warning",   value=True)
        do_daily    = cc.checkbox("Daily summary report",    value=True)
        submitted   = st.form_submit_button("Send Test Alerts", width='stretch')

    if submitted:
        # Bug fix: validate all fields before calling send functions
        if not sender or not pwd or not recip:
            st.error("Please fill in Gmail address, App Password, and recipient.")
        elif len(pwd.replace(' ','')) != 16:
            st.warning("App Password must be exactly 16 characters — check your Google account.")
        else:
            try:
                from alerts import (configure_alerts, send_restock_alert,
                                    send_forecast_alert, send_daily_summary)
                configure_alerts(sender, pwd, recip)
                restock_rpt = get_restock(df)
                fdf         = get_ensemble(df)
                hist_avg    = df.resample('D',on='invoice_date')['total_sales'].sum().mean()

                with st.spinner("Sending..."):
                    if do_restock:
                        ok = send_restock_alert(restock_rpt)
                        st.success("Restock alert sent!") if ok else st.error("Restock alert failed.")
                    if do_forecast:
                        ok = send_forecast_alert(fdf, hist_avg)
                        st.success("Forecast alert sent!") if ok else st.error("Forecast alert failed.")
                    if do_daily:
                        ok = send_daily_summary(df, restock_rpt, fdf)
                        st.success("Daily summary sent!") if ok else st.error("Daily summary failed.")
            except Exception as e:
                st.error(f"Alert error: {e}")

    st.markdown("---")
    st.subheader("Automate with environment variables")
    st.code("""
export ALERT_EMAIL="you@gmail.com"
export ALERT_PASSWORD="xxxx xxxx xxxx xxxx"
export ALERT_RECIPIENT="manager@company.com"

python run_pipeline.py    # alerts fire automatically
    """, language="bash")
    footer()
