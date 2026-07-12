import pandas as pd
import yfinance as yf
import xgboost as xgb
from ta.momentum import RSIIndicator
from ta.trend import MACD, SMAIndicator
from ta.volatility import BollingerBands
from sklearn.metrics import accuracy_score, classification_report
import pickle


def fetch_and_prepare_data(symbol="BTC-USD", start="2020-01-01", end="2026-06-01"):
    # 1. Fetch daily data
    print("Downloading historical data...")
    df = yf.download(symbol, start=start, end=end,actions=True)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # 2. Feature
    print("Calculating technical features...")
    # Trend: 20-day Simple Moving Average
    df['SMA_20'] = SMAIndicator(close=df['Close'].squeeze(), window=20).sma_indicator()

    # Momentum: Relative Strength Index (RSI)
    df['RSI'] = RSIIndicator(close=df['Close'].squeeze(), window=14).rsi()

    # Volatility: Bollinger Bands Width
    bb = BollingerBands(close=df['Close'].squeeze(), window=20, window_dev=2)
    df['BB_Width'] = bb.bollinger_wband()

    # Momentum: MACD
    macd = MACD(close=df['Close'].squeeze())
    df['MACD_diff'] = macd.macd_diff()

    # 3. Define the Target (Label)
    # If tomorrow's close is higher than today's close, Target = 1 (Buy), else 0 (Sell/Hold)
    df['Future_Return'] = df['Close'].shift(-1) - df['Close']
    df['Target'] = (df['Future_Return'] > 0).astype(int)

    # NaN values cleanup
    df.dropna(inplace=True)
    return df


def train_model(df):
    # Features to feed the AI
    feature_columns = ['SMA_20', 'RSI', 'BB_Width', 'MACD_diff', 'Volume']
    x = df[feature_columns]
    y = df['Target']

    # Split data: 80% for training, 20% for testing (sequentially)
    split_index = int(len(df) * 0.8)
    x_train, x_test = x.iloc[:split_index], x.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    # Initialize and train the XGBoost Classifier
    print("\nTraining XGBoost Model...")
    model = xgb.XGBClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=4,
        random_state=42
    )
    model.fit(x_train, y_train)

    # Evaluate the model
    predictions = model.predict(x_test)
    acc = accuracy_score(y_test, predictions)
    print(f"Model Accuracy on Unseen Data: {acc * 100:.2f}%\n")
    print(classification_report(y_test, predictions))

    # Save the trained model to disk for Phase 4 (Live Inference)
    with open('xgb_trading_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    print("Model saved as 'xgb_trading_model.pkl'")

if __name__ == "__main__":
    data = fetch_and_prepare_data()
    # print(data[['Close', 'SMA_20', 'RSI', 'Target']].tail())
    train_model(data)