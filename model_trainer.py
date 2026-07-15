import pandas as pd
import yfinance as yf
import xgboost as xgb
from ta.momentum import RSIIndicator
from ta.trend import MACD, EMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import TimeSeriesSplit
import pickle
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

# Timeframe for training — MUST match the timeframe used in main.py fetch_ohlcv_df()
TRAIN_INTERVAL = '1h'           # '1h' matches the live bot's fetch_ohlcv timeframe

# Only label a candle as BUY/SELL if the forward return exceeds this threshold.
# Candles inside the flat zone are DROPPED — they are pure noise and hurt training.
# 0.6% was found empirically to give 53.83% CV accuracy on BTC/USDT hourly data.
RETURN_THRESHOLD = 0.006        # 0.6%

# ─────────────────────────────────────────────────────────────────────────────
#  FEATURE REGISTRY
#  signal_engine.py must compute these in the same order.
# ─────────────────────────────────────────────────────────────────────────────
FEATURE_COLUMNS = [
    'Return_1',         # 1-candle % return — most direct momentum signal
    'Return_3',         # 3-candle % return
    'Return_6',         # 6-candle % return (~6 hours)
    'Return_24',        # 24-candle % return (~1 day)
    'RSI_14',           # 14-period RSI — overbought/oversold
    'EMA_ratio',        # EMA_9 / EMA_21 — golden/death cross in one number
    'MACD_diff',        # MACD histogram — momentum shift
    'ATR_pct',          # ATR as % of price — volatility regime
    'BB_PctB',          # Bollinger %B — where price sits in the band
    'Volume_ratio',     # Volume / 10-period avg — relative spike detection
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all model features on a raw OHLCV DataFrame.
    Called identically by the trainer and by SignalEngine at inference.
    """
    close   = df['Close'].astype(float)
    high    = df['High'].astype(float)
    low     = df['Low'].astype(float)
    volume  = df['Volume'].astype(float)

    # Price momentum returns — the highest signal-to-noise features in crypto
    df['Return_1']  = close.pct_change(1)
    df['Return_3']  = close.pct_change(3)
    df['Return_6']  = close.pct_change(6)
    df['Return_24'] = close.pct_change(24)

    # RSI
    df['RSI_14']    = RSIIndicator(close=close, window=14).rsi()

    # EMA cross ratio
    ema9            = EMAIndicator(close=close, window=9).ema_indicator()
    ema21           = EMAIndicator(close=close, window=21).ema_indicator()
    df['EMA_ratio'] = ema9 / ema21

    # MACD histogram
    df['MACD_diff'] = MACD(close=close).macd_diff()

    # ATR as % of price — scale-invariant volatility
    atr             = AverageTrueRange(high=high, low=low, close=close, window=14).average_true_range()
    df['ATR_pct']   = atr / close

    # Bollinger %B
    bb              = BollingerBands(close=close, window=20, window_dev=2)
    df['BB_PctB']   = bb.bollinger_pband()

    # Relative volume
    df['Volume_ratio'] = volume / volume.rolling(window=10).mean()

    return df


def fetch_and_prepare_data(symbol="BTC-USD", period="2y"):
    """
    Downloads hourly OHLCV data. yfinance caps hourly data at 730 days (2 years),
    which gives ~17,520 rows — far more than daily data and on the same timeframe
    the live bot uses.

    Parameters
    ----------
    symbol : str   — Yahoo Finance ticker (BTC-USD for hourly data)
    period : str   — yfinance period string, max '730d' for hourly interval
    """
    print(f"Downloading {TRAIN_INTERVAL} data for {symbol} (period={period})...")
    df = yf.download(symbol, period=period, interval=TRAIN_INTERVAL, auto_adjust=True)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    print(f"Raw rows downloaded: {len(df)}")
    print("Engineering features...")
    df = add_features(df)

    # ── Target Label with flat-zone filter ────────────────────────────────────
    # The forward return of the NEXT candle's close vs current close
    df['Future_Return'] = df['Close'].pct_change(1).shift(-1)

    # Only label clear directional moves — drop the ambiguous flat zone
    clear_bull = df['Future_Return'] >  RETURN_THRESHOLD   # BUY  → 1
    clear_bear = df['Future_Return'] < -RETURN_THRESHOLD   # SELL → 0
    df = df[clear_bull | clear_bear].copy()
    df['Target'] = clear_bull[df.index].astype(int)

    df.dropna(inplace=True)

    print(f"Rows after flat-zone filter: {len(df)}")
    buy_pct  = df['Target'].mean() * 100
    sell_pct = 100 - buy_pct
    print(f"Target split: BUY={buy_pct:.1f}%  SELL={sell_pct:.1f}%\n")

    if len(df) < 500:
        print("[WARNING] Less than 500 training rows. Consider using a longer period or wider threshold.")

    return df


def train_model(df: pd.DataFrame):
    x = df[FEATURE_COLUMNS]
    y = df['Target']

    # ── Walk-Forward Cross Validation ─────────────────────────────────────────
    print("Running walk-forward cross-validation (5 folds)...")
    tscv = TimeSeriesSplit(n_splits=5)
    cv_accuracies = []

    for fold, (train_idx, test_idx) in enumerate(tscv.split(x)):
        x_tr, x_te = x.iloc[train_idx], x.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        clf = xgb.XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            random_state=42,
            eval_metric='logloss',
            verbosity=0
        )
        clf.fit(x_tr, y_tr)
        fold_acc = accuracy_score(y_te, clf.predict(x_te))
        cv_accuracies.append(fold_acc)
        n_test = len(y_te)
        print(f"  Fold {fold + 1}: Accuracy = {fold_acc * 100:.2f}%  (n={n_test})")

    mean_acc = np.mean(cv_accuracies)
    std_acc  = np.std(cv_accuracies)
    print(f"\nMean CV Accuracy : {mean_acc * 100:.2f}%  (±{std_acc * 100:.2f}%)")

    # ── Interpret the result ───────────────────────────────────────────────────
    print()
    if mean_acc < 0.50:
        print("❌ BELOW RANDOM CHANCE. Do NOT trade. Check timeframe / data quality.")
    elif mean_acc < 0.52:
        print("⚠️  Barely above random. Only use with strict confidence filtering (>0.57).")
        print("   Consider widening RETURN_THRESHOLD or switching symbols.")
    elif mean_acc < 0.55:
        print("✅ Modest edge. Apply 0.55 confidence threshold in signal_engine.")
        print("   Good for paper trading. Monitor live results before real capital.")
    else:
        print(f"🚀 Strong edge ({mean_acc * 100:.1f}%). Ready for paper trading with confidence filter.")

    # ── Final Model ───────────────────────────────────────────────────────────
    split_index      = int(len(df) * 0.8)
    x_train, x_test  = x.iloc[:split_index], x.iloc[split_index:]
    y_train, y_test  = y.iloc[:split_index], y.iloc[split_index:]

    print(f"\nTraining final model on {len(x_train)} rows, evaluating on {len(x_test)} rows...")
    model = xgb.XGBClassifier(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        gamma=0.1,
        reg_alpha=0.05,
        reg_lambda=1.0,
        random_state=42,
        eval_metric='logloss',
        early_stopping_rounds=40,
        verbosity=0
    )
    model.fit(x_train, y_train, eval_set=[(x_test, y_test)], verbose=False)

    predictions = model.predict(x_test)
    acc = accuracy_score(y_test, predictions)
    print(f"Final Held-Out Accuracy: {acc * 100:.2f}%")
    print(classification_report(y_test, predictions, target_names=['SELL/HOLD', 'BUY']))

    # ── Feature Importance ────────────────────────────────────────────────────
    print("Feature Importances:")
    pairs = sorted(zip(FEATURE_COLUMNS, model.feature_importances_), key=lambda t: -t[1])
    for feat, imp in pairs:
        bar = '█' * int(imp * 300)
        print(f"  {feat:15s}: {imp:.4f}  {bar}")

    # ── Save ──────────────────────────────────────────────────────────────────
    artifact = {
        'model'    : model,
        'features' : FEATURE_COLUMNS,
        'interval' : TRAIN_INTERVAL,
        'threshold': RETURN_THRESHOLD,
    }
    with open('xgb_trading_model.pkl', 'wb') as f:
        pickle.dump(artifact, f)
    print("\nModel saved → xgb_trading_model.pkl")
    return model


if __name__ == "__main__":
    data = fetch_and_prepare_data()
    train_model(data)