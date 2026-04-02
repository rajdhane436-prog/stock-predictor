import yfinance as yf
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

# -----------------------------
# 1. Download stock data
# -----------------------------
print("Downloading stock data...")
df = yf.download("AAPL", start="2018-01-01", end="2025-01-01")

# -----------------------------
# 2. Create returns
# -----------------------------
df["Return"] = df["Close"].pct_change()

# Lag features (important)
df["Lag1"] = df["Return"].shift(1)
df["Lag2"] = df["Return"].shift(2)
df["Lag3"] = df["Return"].shift(3)

# Moving averages
df["MA5"] = df["Close"].rolling(5).mean()
df["MA20"] = df["Close"].rolling(20).mean()

# Volume change
df["Volume_Change"] = df["Volume"].pct_change()

# -----------------------------
# 3. Target = next day up/down
# -----------------------------
df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

# -----------------------------
# 4. Prepare data
# -----------------------------
features = [
    "Lag1",
    "Lag2",
    "Lag3",
    "MA5",
    "MA20",
    "Volume_Change"
]

df = df.dropna()

X = df[features]
y = df["Target"]

# -----------------------------
# 5. Train test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# -----------------------------
# 6. Train model
# -----------------------------
print("Training model...")

model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    random_state=42
)

model.fit(X_train, y_train)

# -----------------------------
# 7. Predict
# -----------------------------
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", round(accuracy * 100, 2), "%")