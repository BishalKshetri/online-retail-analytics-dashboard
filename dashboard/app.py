import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Retail Analytics Dashboard", layout="wide")

# --- Load data ---
@st.cache_data
def load_data():
    df = pd.read_csv("data/processed/online_retail_clean.csv", parse_dates=['InvoiceDate'])
    rfm = pd.read_csv("data/processed/rfm_with_clusters.csv")
    forecast_daily = pd.read_csv("data/processed/forecast_daily.csv", parse_dates=['ds'])
    forecast_weekly = pd.read_csv("data/processed/forecast_weekly.csv", parse_dates=['ds'])
    return df, rfm, forecast_daily, forecast_weekly

df, rfm, forecast_daily, forecast_weekly = load_data()

# --- Sidebar filters ---
st.sidebar.header("Filters")
countries = st.sidebar.multiselect(
    "Country", options=sorted(df['Country'].unique()), default=[]
)
date_range = st.sidebar.date_input(
    "Date Range",
    value=(df['InvoiceDate'].min().date(), df['InvoiceDate'].max().date()),
    min_value=df['InvoiceDate'].min().date(),
    max_value=df['InvoiceDate'].max().date()
)

filtered_df = df.copy()
if countries:
    filtered_df = filtered_df[filtered_df['Country'].isin(countries)]
if len(date_range) == 2:
    filtered_df = filtered_df[
        (filtered_df['InvoiceDate'].dt.date >= date_range[0]) &
        (filtered_df['InvoiceDate'].dt.date <= date_range[1])
    ]

st.title("Online Retail Analytics Dashboard")
st.caption("Customer segmentation and sales forecasting — UCI Online Retail II dataset (2009-2011)")

# --- KPI row ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Revenue", f"£{filtered_df['TotalPrice'].sum():,.0f}")
col2.metric("Total Orders", f"{filtered_df['Invoice'].nunique():,}")
col3.metric("Unique Customers", f"{filtered_df['Customer ID'].nunique():,}")
col4.metric("Countries", f"{filtered_df['Country'].nunique()}")

tab1, tab2, tab3 = st.tabs(["📈 Sales Overview", "👥 Customer Segments", "🔮 Forecast"])

# ============ TAB 1: SALES OVERVIEW ============
with tab1:
    monthly = filtered_df.set_index('InvoiceDate').resample('ME')['TotalPrice'].sum().reset_index()
    fig1 = px.line(monthly, x='InvoiceDate', y='TotalPrice', markers=True,
                    title="Monthly Revenue Trend", labels={'TotalPrice':'Revenue (£)', 'InvoiceDate':'Month'})
    st.plotly_chart(fig1, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        top_products = filtered_df.groupby('Description')['TotalPrice'].sum().nlargest(10).sort_values()
        fig2 = px.bar(top_products, orientation='h', title="Top 10 Products by Revenue",
                       labels={'value':'Revenue (£)', 'Description':''})
        st.plotly_chart(fig2, use_container_width=True)
    with c2:
        top_countries = filtered_df[filtered_df['Country']!='United Kingdom'].groupby('Country')['TotalPrice'].sum().nlargest(10).sort_values()
        fig3 = px.bar(top_countries, orientation='h', title="Top 10 Non-UK Markets",
                       labels={'value':'Revenue (£)', 'Country':''})
        st.plotly_chart(fig3, use_container_width=True)

# ============ TAB 2: CUSTOMER SEGMENTS ============
with tab2:
    c1, c2 = st.columns(2)
    with c1:
        seg_counts = rfm['Segment'].value_counts().reset_index()
        seg_counts.columns = ['Segment', 'Count']
        fig4 = px.pie(seg_counts, names='Segment', values='Count', title="Customer Segments (Rule-Based RFM)")
        st.plotly_chart(fig4, use_container_width=True)
    with c2:
        seg_revenue = rfm.groupby('Segment')['Monetary'].sum().reset_index().sort_values('Monetary', ascending=False)
        fig5 = px.bar(seg_revenue, x='Segment', y='Monetary', title="Revenue Contribution by Segment",
                       labels={'Monetary':'Total Revenue (£)'})
        st.plotly_chart(fig5, use_container_width=True)

    st.subheader("Segment Details")
    segment_pick = st.selectbox("Drill into a segment", options=rfm['Segment'].unique())
    st.dataframe(
        rfm[rfm['Segment']==segment_pick][['Customer ID','Recency','Frequency','Monetary','Segment']]
        .sort_values('Monetary', ascending=False),
        use_container_width=True
    )

# ============ TAB 3: FORECAST ============
with tab3:
    horizon = st.radio("Forecast Granularity", ["Daily (90-day)", "Weekly (12-week)"], horizontal=True)

    fc = forecast_daily if horizon.startswith("Daily") else forecast_weekly
    actual = df.set_index('InvoiceDate').resample('D' if horizon.startswith("Daily") else 'W')['TotalPrice'].sum().reset_index()
    actual.columns = ['ds', 'y']

    fig6 = go.Figure()
    fig6.add_trace(go.Scatter(x=actual['ds'], y=actual['y'], name='Actual', mode='lines'))
    fig6.add_trace(go.Scatter(x=fc['ds'], y=fc['yhat'], name='Forecast', mode='lines'))
    fig6.add_trace(go.Scatter(x=fc['ds'], y=fc['yhat_upper'], mode='lines', line=dict(width=0), showlegend=False))
    fig6.add_trace(go.Scatter(x=fc['ds'], y=fc['yhat_lower'], mode='lines', line=dict(width=0),
                               fill='tonexty', fillcolor='rgba(255,165,0,0.2)', name='Confidence Interval'))
    fig6.update_layout(title=f"Revenue Forecast — {horizon}", xaxis_title="Date", yaxis_title="Revenue (£)")
    st.plotly_chart(fig6, use_container_width=True)

    st.caption("Model: Prophet with yearly + weekly seasonality (multiplicative). Weekly MAPE: 16.6% | Daily MAPE: 34.3%")