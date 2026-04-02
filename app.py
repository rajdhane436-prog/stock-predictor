import streamlit as st
import yfinance as yf
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
import ta

# -----------------------------
# Page setup
# -----------------------------
st.set_page_config(page_title="Stock Predictor", page_icon="📈")

st.title("📈 Stock Price Direction Predictor")
st.write("Predict whether stock price goes UP or DOWN tomorrow")

# -----------------------------
# User input
# -----------------------------
ticker = st.text_input("Enter Stock Symbol", "AAPL")

if st.button("Predict"):
    with st.spinner("Analyzing stock data..."):

        # -----------------------------
        # Download stock data
        # -----------------------------
        df = yf.download(ticker, start="2018-01-01", end="2025-01-01")

        if df.empty:
            st.error("Invalid stock symbol or no data found.")
            st.stop()

        # -----------------------------
        # Fix close prices shape
        # -----------------------------
        close_prices = df["Close"].squeeze()

        # -----------------------------
        # Create technical indicators
        # -----------------------------
        df["RSI"] = ta.momentum.RSIIndicator(close_prices).rsi()
        df["MACD"] = ta.trend.MACD(close_prices).macd()
        df["MA5"] = close_prices.rolling(5).mean()
        df["MA20"] = close_prices.rolling(20).mean()
        df["Volume_Change"] = df["Volume"].pct_change()
        df["Momentum"] = close_prices - close_prices.shift(3)

        # -----------------------------
        # Create target
        # -----------------------------
        df["Target"] = (close_prices.shift(-1) > close_prices).astype(int)

        # -----------------------------
        # Select features
        # -----------------------------
        features = [
            "RSI",
            "MACD",
            "MA5",
            "MA20",
            "Volume_Change",
            "Momentum"
        ]

        df = df.dropna()

        X = df[features]
        y = df["Target"]

        # -----------------------------
        # Train-test split
        # -----------------------------
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )

        # -----------------------------
        # Train model
        # -----------------------------
        model = XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            random_state=42
        )

        model.fit(X_train, y_train)

        # -----------------------------
        # Accuracy
        # -----------------------------
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)

        # -----------------------------
        # Tomorrow prediction
        # -----------------------------
        latest_data = X.iloc[-1:]
        tomorrow_pred = model.predict(latest_data)[0]

        # -----------------------------
        # Show results
        # -----------------------------
        st.subheader(f"📊 Model Accuracy: {round(accuracy * 100, 2)}%")

        if tomorrow_pred == 1:
            st.success("Prediction: 📈 UP Tomorrow")
        else:
            st.error("Prediction: 📉 DOWN Tomorrow")

        # -----------------------------
        # Stock chart
        # -----------------------------
        st.subheader(f"📉 {ticker} Closing Price Chart")
        st.line_chart(close_prices)