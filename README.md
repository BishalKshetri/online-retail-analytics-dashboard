# Online Retail Analytics Dashboard

An end-to-end data analytics project covering data cleaning, exploratory analysis, customer segmentation (RFM + K-Means), and sales forecasting (Prophet) — delivered as an interactive Streamlit dashboard.

## Problem Statement

Retail businesses generate large volumes of raw transaction data but often lack the tooling to turn it into actionable insight. This project takes ~1 million raw e-commerce transactions and answers three business questions:
1. What are the overall sales trends, and which products/markets drive revenue?
2. Who are the most valuable customers, and which are at risk of churning?
3. What will revenue look like over the coming weeks/months?

## Dataset

**Online Retail II** (UCI Machine Learning Repository) — real transaction-level data from a UK-based online retailer, December 2009 to December 2011.
- ~1.05M raw rows, 8 columns (Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, Country)
- Source: https://archive.ics.uci.edu/dataset/502/online+retail+ii

## Project Structure

```
project/
├── data/
│   ├── raw/                  # original downloaded dataset
│   └── processed/            # cleaned data, RFM tables, forecasts
├── notebooks/
│   ├── 01_cleaning.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_rfm_segmentation.ipynb
│   └── 04_forecasting.ipynb
├── outputs/                  # saved chart images
├── dashboard/
│   └── app.py                # Streamlit dashboard
├── requirements.txt
└── README.md
```

## Methodology

### 1. Data Cleaning
- Removed 236,682 rows (22.6%) with missing Customer ID — required for customer-level analysis
- Removed cancelled orders (Invoice starting with 'C') — 19,261 rows (1.84%)
- Removed non-product transaction codes (manual adjustments, postage, bank charges)
- Result: 790,755 clean transactions across 5,844 customers and 41 countries

### 2. Exploratory Data Analysis
- Identified strong yearly seasonality — revenue peaks in November (pre-holiday buying)
- EIRE (Ireland) is the largest non-UK market by revenue
- Business does not operate on Saturdays (near-zero weekend sales)

### 3. Customer Segmentation (RFM + K-Means)
- Computed Recency, Frequency, and Monetary value per customer
- Rule-based segmentation (quantile scoring) into 5 business-friendly segments: Champions, Loyal Customers, Potential Loyalists, At Risk, Lost
- K-Means clustering (k=5, chosen via elbow method) applied on scaled/log-transformed RFM features as an unsupervised comparison
- **Key finding:** K-Means surfaced a segment invisible to rule-based scoring — roughly 884 customers with above-average historical spend who have been inactive for over a year, a high-value win-back opportunity that was split across two segments in the rule-based approach

### 4. Sales Forecasting
- Prophet model with yearly + weekly seasonality (multiplicative mode)
- Daily forecast: MAE £11,641, MAPE 34.3% (excluding zero-revenue Saturdays)
- Weekly forecast: MAE £35,829, MAPE 16.6% — weekly aggregation reduces noise and is more suitable for business planning
- Correctly captures the weekly Saturday dip and the seasonal ramp into the holiday period

## Dashboard

Built with Streamlit + Plotly, three views:
- **Sales Overview** — revenue trends, top products, top markets, with country/date filters
- **Customer Segments** — RFM segment breakdown, revenue contribution by segment, drill-down table
- **Forecast** — daily/weekly revenue forecast with confidence intervals

## How to Run

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, Prophet, Statsmodels, Matplotlib, Seaborn, Plotly, Streamlit

## Author

Bishal Kshetri — Data Analyst
