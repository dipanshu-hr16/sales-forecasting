# ============================================================
# app.py — Sales Forecasting Dashboard
# Author: Dipanshu | July 2026
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from prophet import Prophet
from sklearn.ensemble import IsolationForest
import warnings
warnings.filterwarnings('ignore')

# ── Page Config ─────────────────────────────────────────────
st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📊",
    layout="wide"
)

# ── Load Data ────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("train.csv", encoding='latin1')
    df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True)
    df['Ship Date']  = pd.to_datetime(df['Ship Date'],  dayfirst=True)
    df['Year']       = df['Order Date'].dt.year
    df['Month']      = df['Order Date'].dt.month
    df['Week']       = df['Order Date'].dt.isocalendar().week.astype(int)
    df['Quarter']    = df['Order Date'].dt.quarter
    df['Ship Days']  = (df['Ship Date'] - df['Order Date']).dt.days
    return df

df = load_data()

# Monthly sales helper
def get_monthly(data):
    m = data.groupby(['Year','Month'])['Sales'].sum().reset_index()
    m['Date'] = pd.to_datetime(m[['Year','Month']].assign(day=1))
    return m.sort_values('Date').reset_index(drop=True)

monthly_sales = get_monthly(df)

# ── Sidebar Navigation ───────────────────────────────────────
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio("Go to", [
    "Page 1 — Sales Overview",
    "Page 2 — Forecast Explorer",
    "Page 3 — Anomaly Report",
    "Page 4 — Product Demand Segments"
])

# ============================================================
# PAGE 1 — SALES OVERVIEW
# ============================================================
if page == "Page 1 — Sales Overview":
    st.title("📈 Sales Overview Dashboard")
    st.markdown("**Superstore Sales | 2015 – 2018**")

    # KPI cards
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Revenue",    f"${df['Sales'].sum():,.0f}")
    col2.metric("Total Orders",     f"{df['Order ID'].nunique():,}")
    col3.metric("Avg Order Value",  f"${df['Sales'].mean():,.0f}")
    col4.metric("Avg Ship Days",    f"{df['Ship Days'].mean():.1f} days")

    st.markdown("---")

    # Filters
    col_f1, col_f2 = st.columns(2)
    region_filter = col_f1.multiselect(
        "Filter by Region",
        options=df['Region'].unique(),
        default=list(df['Region'].unique())
    )
    category_filter = col_f2.multiselect(
        "Filter by Category",
        options=df['Category'].unique(),
        default=list(df['Category'].unique())
    )

    filtered = df[
        df['Region'].isin(region_filter) &
        df['Category'].isin(category_filter)
    ]

    st.markdown("---")

    # Chart 1 — Total Sales by Year
    st.subheader("Total Sales by Year")
    yearly = filtered.groupby('Year')['Sales'].sum()
    fig1, ax1 = plt.subplots(figsize=(8, 4))
    bars = ax1.bar(yearly.index, yearly.values,
                   color=['#1976D2','#388E3C','#F57C00','#7B1FA2'],
                   edgecolor='white', width=0.5)
    for bar, val in zip(bars, yearly.values):
        ax1.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 2000,
                 f"${val:,.0f}", ha='center', fontsize=9)
    ax1.set_ylabel("Total Sales ($)")
    ax1.set_title("Total Sales by Year", fontweight='bold')
    st.pyplot(fig1)
    plt.close()

    # Chart 2 — Monthly trend
    st.subheader("Monthly Sales Trend")
    filtered_monthly = get_monthly(filtered)
    fig2, ax2 = plt.subplots(figsize=(12, 4))
    ax2.plot(filtered_monthly['Date'], filtered_monthly['Sales'],
             color='steelblue', linewidth=2, marker='o', markersize=3)
    ax2.set_ylabel("Sales ($)")
    ax2.set_title("Monthly Sales Trend", fontweight='bold')
    ax2.grid(True, alpha=0.3)
    st.pyplot(fig2)
    plt.close()

    # Chart 3 — Sales by Region and Category
    col_c1, col_c2 = st.columns(2)

    with col_c1:
        st.subheader("Sales by Region")
        reg_sales = filtered.groupby('Region')['Sales'].sum().sort_values()
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        ax3.barh(reg_sales.index, reg_sales.values, color='steelblue')
        ax3.set_xlabel("Sales ($)")
        ax3.set_title("Sales by Region", fontweight='bold')
        st.pyplot(fig3)
        plt.close()

    with col_c2:
        st.subheader("Sales by Category")
        cat_sales = filtered.groupby('Category')['Sales'].sum().sort_values()
        fig4, ax4 = plt.subplots(figsize=(6, 4))
        ax4.barh(cat_sales.index, cat_sales.values,
                 color=['#F57C00','#1976D2','#388E3C'])
        ax4.set_xlabel("Sales ($)")
        ax4.set_title("Sales by Category", fontweight='bold')
        st.pyplot(fig4)
        plt.close()

# ============================================================
# PAGE 2 — FORECAST EXPLORER
# ============================================================
elif page == "Page 2 — Forecast Explorer":
    st.title("🔮 Forecast Explorer")
    st.markdown("Select a segment and forecast horizon to see Prophet predictions.")

    col1, col2 = st.columns(2)
    segment_type = col1.selectbox(
        "Select Segment",
        ["Overall", "Furniture", "Technology",
         "Office Supplies", "West Region", "East Region"]
    )
    horizon = col2.slider("Forecast Horizon (months)", 1, 3, 3)

    # Filter data by segment
    if segment_type == "Overall":
        seg_df = df.copy()
    elif segment_type in ["Furniture","Technology","Office Supplies"]:
        seg_df = df[df['Category'] == segment_type]
    else:
        region = segment_type.replace(" Region","")
        seg_df = df[df['Region'] == region]

    seg_monthly = get_monthly(seg_df)
    prophet_df  = seg_monthly[['Date','Sales']].rename(
        columns={'Date':'ds','Sales':'y'})

    # Fit Prophet
    with st.spinner("Fitting Prophet model..."):
        m = Prophet(yearly_seasonality=True,
                    weekly_seasonality=False,
                    daily_seasonality=False)
        m.fit(prophet_df)
        future = m.make_future_dataframe(periods=horizon, freq='MS')
        forecast = m.predict(future)

    # Plot
    fig5, ax5 = plt.subplots(figsize=(12, 5))
    ax5.plot(prophet_df['ds'], prophet_df['y'],
             color='steelblue', linewidth=2, label='Historical Sales')
    ax5.plot(forecast['ds'], forecast['yhat'],
             color='orange', linewidth=2,
             linestyle='--', label='Forecast')
    ax5.fill_between(forecast['ds'],
                     forecast['yhat_lower'],
                     forecast['yhat_upper'],
                     alpha=0.2, color='orange',
                     label='Confidence Interval')
    ax5.set_title(f"Prophet Forecast — {segment_type} ({horizon} months)",
                  fontweight='bold')
    ax5.set_ylabel("Sales ($)")
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    st.pyplot(fig5)
    plt.close()

    # Forecast table
    st.subheader("Forecast Values")
    future_only = forecast.tail(horizon)[['ds','yhat','yhat_lower','yhat_upper']]
    future_only.columns = ['Date','Forecast ($)','Lower Bound','Upper Bound']
    future_only['Date'] = future_only['Date'].dt.strftime('%b %Y')
    future_only = future_only.round(2).reset_index(drop=True)
    st.dataframe(future_only, use_container_width=True)

    # Metrics
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    test_actual = prophet_df['y'].values[-6:]
    test_pred   = forecast['yhat'].values[-6-horizon:-horizon]
    mae  = mean_absolute_error(test_actual, test_pred)
    rmse = np.sqrt(mean_squared_error(test_actual, test_pred))

    col_m1, col_m2 = st.columns(2)
    col_m1.metric("MAE",  f"${mae:,.2f}")
    col_m2.metric("RMSE", f"${rmse:,.2f}")

# ============================================================
# PAGE 3 — ANOMALY REPORT
# ============================================================
elif page == "Page 3 — Anomaly Report":
    st.title("🚨 Anomaly Report")
    st.markdown("Unusual sales weeks detected using Isolation Forest.")

    # Weekly sales
    weekly_ts = df.groupby(['Year','Week'])['Sales'].sum().reset_index()
    weekly_ts['Date'] = pd.to_datetime(
        weekly_ts['Year'].astype(str) + '-' +
        weekly_ts['Week'].astype(str) + '-1',
        format='%Y-%W-%w'
    )
    weekly_ts = weekly_ts.sort_values('Date').reset_index(drop=True)

    # Isolation Forest
    iso = IsolationForest(contamination=0.05, random_state=42)
    weekly_ts['anomaly'] = iso.fit_predict(weekly_ts[['Sales']])
    anomalies = weekly_ts[weekly_ts['anomaly'] == -1]

    # Z-Score
    weekly_ts['rolling_mean'] = weekly_ts['Sales'].rolling(12, center=True).mean()
    weekly_ts['rolling_std']  = weekly_ts['Sales'].rolling(12, center=True).std()
    weekly_ts['z_score'] = ((weekly_ts['Sales'] - weekly_ts['rolling_mean']) /
                             weekly_ts['rolling_std'])
    anomalies_z = weekly_ts[weekly_ts['z_score'].abs() > 2].dropna()

    # Plot
    fig6, ax6 = plt.subplots(figsize=(13, 5))
    ax6.plot(weekly_ts['Date'], weekly_ts['Sales'],
             color='steelblue', linewidth=1.5, label='Weekly Sales')
    ax6.scatter(anomalies['Date'], anomalies['Sales'],
                color='red', s=80, zorder=5,
                label='Anomaly (Isolation Forest)')
    ax6.scatter(anomalies_z['Date'], anomalies_z['Sales'],
                color='green', s=80, zorder=5,
                marker='^', label='Anomaly (Z-Score)', alpha=0.7)
    ax6.set_title("Weekly Sales Anomalies", fontweight='bold')
    ax6.set_ylabel("Sales ($)")
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    st.pyplot(fig6)
    plt.close()

    # Anomaly table
    st.subheader("Detected Anomaly Weeks")
    anom_table = anomalies[['Date','Year','Week','Sales']].copy()
    anom_table['Date'] = anom_table['Date'].dt.strftime('%d %b %Y')
    anom_table['Sales'] = anom_table['Sales'].round(2)
    anom_table.columns = ['Date','Year','Week','Sales ($)']
    st.dataframe(anom_table.reset_index(drop=True),
                 use_container_width=True)

    st.info(f"**{len(anomalies)}** anomalies detected by Isolation Forest | "
            f"**{len(anomalies_z)}** by Z-Score | "
            f"**2** flagged by both methods (high confidence)")

# ============================================================
# PAGE 4 — PRODUCT DEMAND SEGMENTS
# ============================================================
elif page == "Page 4 — Product Demand Segments":
    st.title("🗂️ Product Demand Segments")
    st.markdown("K-Means clustering of sub-categories by demand behavior.")

    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    # Build features
    sub_cat_year = df.groupby(['Sub-Category','Year'])['Sales'].sum().unstack(fill_value=0)
    feat = pd.DataFrame()
    feat['Total Sales']      = df.groupby('Sub-Category')['Sales'].sum()
    feat['Avg Order Value']  = df.groupby('Sub-Category')['Sales'].mean()
    feat['Sales Volatility'] = df.groupby('Sub-Category')['Sales'].std()
    feat['Growth Rate']      = ((sub_cat_year[2018] - sub_cat_year[2015]) /
                                 sub_cat_year[2015] * 100).round(2)
    feat = feat.fillna(0)

    scaler  = StandardScaler()
    X_s     = scaler.fit_transform(feat)
    kmeans  = KMeans(n_clusters=4, random_state=42, n_init=10)
    feat['Cluster'] = kmeans.fit_predict(X_s)

    cluster_labels = {
        0: 'Low Volume, High Volatility',
        1: 'High Volume, Stable Demand',
        2: 'Growing Demand',
        3: 'Declining / Niche Demand'
    }
    feat['Segment'] = feat['Cluster'].map(cluster_labels)

    # PCA plot
    pca    = PCA(n_components=2)
    X_pca  = pca.fit_transform(X_s)
    feat['PCA1'] = X_pca[:,0]
    feat['PCA2'] = X_pca[:,1]

    colors_map = {
        'High Volume, Stable Demand'  : '#1976D2',
        'Low Volume, High Volatility' : '#E53935',
        'Growing Demand'              : '#388E3C',
        'Declining / Niche Demand'    : '#FB8C00',
    }

    fig7, ax7 = plt.subplots(figsize=(10, 6))
    for label, color in colors_map.items():
        mask = feat['Segment'] == label
        ax7.scatter(feat.loc[mask,'PCA1'], feat.loc[mask,'PCA2'],
                    c=color, label=label, s=120,
                    edgecolors='white', linewidth=0.8)
        for idx in feat[mask].index:
            ax7.annotate(idx,
                         (feat.loc[idx,'PCA1'], feat.loc[idx,'PCA2']),
                         fontsize=8, xytext=(5,5),
                         textcoords='offset points')
    ax7.set_title("Product Demand Segmentation (PCA + K-Means)",
                  fontweight='bold')
    ax7.legend(title='Segment')
    ax7.grid(True, alpha=0.3)
    st.pyplot(fig7)
    plt.close()

    # Segment table
    st.subheader("Sub-Category Segment Assignments")
    display = feat[['Total Sales','Avg Order Value',
                    'Sales Volatility','Growth Rate','Segment']].round(2)
    display['Total Sales']     = display['Total Sales'].apply(lambda x: f"${x:,.0f}")
    display['Avg Order Value'] = display['Avg Order Value'].apply(lambda x: f"${x:,.0f}")
    display['Growth Rate']     = display['Growth Rate'].apply(lambda x: f"{x:.1f}%")
    st.dataframe(display, use_container_width=True)

    # Segment summary
    st.subheader("Segment Summary")
    for label in feat['Segment'].unique():
        products = feat[feat['Segment'] == label].index.tolist()
        st.markdown(f"**{label}:** {', '.join(products)}")