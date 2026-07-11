import yfinance as yf
from ta.momentum import RSIIndicator
from ta.trend import MACD, SMAIndicator
from ta.volatility import BollingerBands


def fetch_and_prepare_data(symbol="BTC-USD", start="2020-01-01", end="2026-06-01"):
    # 1. Fetch daily data
    print("Downloading historical data...")
    df = yf.download(symbol, start=start, end=end,actions=True)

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


if __name__ == "__main__":
    data = fetch_and_prepare_data()
    print(data[['Close', 'SMA_20', 'RSI', 'Target']].tail())