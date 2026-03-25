import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

# Page config
st.set_page_config(page_title="Stock Predictor", layout="wide")

# Title
st.markdown("<h1 style='text-align: center;'>📈 Stock Trend Predictor</h1>", unsafe_allow_html=True)

# Description
st.markdown("""
### 📊 About  
This app predicts stock price movement using Machine Learning.  
It uses Moving Averages and Returns as features.
""")

# Sidebar
st.sidebar.title("⚙️ Settings")
stock = st.sidebar.text_input("Stock Symbol", "AAPL")
start = st.sidebar.date_input("Start Date", pd.to_datetime("2018-01-01"))
end = st.sidebar.date_input("End Date", pd.to_datetime("2024-01-01"))

# Load data
df = yf.download(stock, start=start, end=end)

if df.empty:
    st.error("No data found. Try another stock.")
else:
    # Feature Engineering
    df['MA10'] = df['Close'].rolling(10).mean()
    df['MA50'] = df['Close'].rolling(50).mean()
    df['Returns'] = df['Close'].pct_change()
    df.dropna(inplace=True)

    # Target
    df['Target'] = np.where(df['Close'].shift(-1) > df['Close'], 1, 0)

    # Model
    X = df[['MA10', 'MA50', 'Returns']]
    y = df['Target']

    split = int(len(df) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)

    # Layout (2 columns)
    col1, col2 = st.columns(2)

    with col1:
        st.metric("📊 Model Accuracy", f"{accuracy:.2f}")

    with col2:
        latest = X.tail(1)
        prediction = model.predict(latest)[0]

        if prediction == 1:
            st.success("📈 Prediction: UP")
        else:
            st.error("📉 Prediction: DOWN")

    # Graph
    st.subheader("📉 Stock Trend")

    fig, ax = plt.subplots(figsize=(12,5))
    ax.plot(df['Close'], label='Close Price', linewidth=2)
    ax.plot(df['MA10'], label='MA10', linestyle='--')
    ax.plot(df['MA50'], label='MA50', linestyle='--')

    ax.set_title("Stock Price Trend")
    ax.legend()
    ax.grid(alpha=0.3)

    st.pyplot(fig)

    # Latest Data
    st.subheader("📋 Latest Data")
    st.dataframe(df[['Close', 'MA10', 'MA50']].tail())