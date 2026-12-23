import streamlit as st
import pandas as pd
from prophet import Prophet
import plotly.graph_objects as go

st.set_page_config(page_title="AI Sales & Inventory Forecaster", layout="wide")
st.title("AI-Driven Sales & Inventory Forecasting System")

# 1. File Upload (with automatic sample data fallback)
uploaded_file = st.file_uploader("Upload Sales CSV (columns: date, sales, current_stock)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success("Showing forecast for your uploaded CSV file.")
else:
    st.info("No file uploaded yet — showing live demo using sample_sales.csv. Upload your own CSV above anytime!")
    df = pd.read_csv("sample_sales.csv")

df['date'] = pd.to_datetime(df['date'])

st.subheader("1. Data Preview")
st.dataframe(df.tail())

# Sidebar controls
st.sidebar.header("Forecast & Inventory Settings")
forecast_days = st.sidebar.slider("Days to Forecast", 7, 90, 30)
lead_time = st.sidebar.number_input("Supplier Lead Time (days)", min_value=1, value=7)
safety_stock = st.sidebar.number_input("Safety Stock Buffer (units)", min_value=0, value=50)

# 2. Prepare data for Prophet (requires 'ds' and 'y')
prophet_df = df[['date', 'sales']].rename(columns={'date': 'ds', 'sales': 'y'})

# 3. Train Model & Forecast
model = Prophet(daily_seasonality=True)
model.fit(prophet_df)
future = model.make_future_dataframe(periods=forecast_days)
forecast = model.predict(future)

# 4. Plot Results
st.subheader("2. Sales Forecast Chart")
fig = go.Figure()
fig.add_trace(go.Scatter(x=prophet_df['ds'], y=prophet_df['y'], name='Actual Sales', mode='lines'))
fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat'], name='Predicted Sales', mode='lines', line=dict(color='orange')))
fig.update_layout(xaxis_title="Date", yaxis_title="Units Sold")
st.plotly_chart(fig, use_container_width=True)

# 5. Inventory Reorder Alert Calculation
avg_daily_demand = forecast['yhat'].tail(forecast_days).mean()
reorder_point = (avg_daily_demand * lead_time) + safety_stock
current_stock = df['current_stock'].iloc[-1] if 'current_stock' in df.columns else 0

st.subheader("3. Inventory Status & Restock Alert")
col1, col2, col3 = st.columns(3)
col1.metric("Avg. Predicted Daily Demand", f"{avg_daily_demand:.1f} units")
col2.metric("Calculated Reorder Point", f"{reorder_point:.0f} units")
col3.metric("Current Stock", f"{current_stock} units")

if current_stock <= reorder_point:
    recommended_order = int((avg_daily_demand * forecast_days) - current_stock + safety_stock)
    st.error(f"Restock Alert: Current stock is below the reorder point! Recommended order quantity: {max(recommended_order, 0)} units.")
else:
    st.success("Inventory Healthy: Current stock is sufficient to cover expected demand.")
