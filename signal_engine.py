import pickle
import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator
from ta.trend import MACD, EMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands


class SignalEngine:
    """
    Loads the pre-trained XGBoost model and produces trade signals
    from a live OHLCV DataFrame.

    Feature computation mirrors model_trainer.add_features() exactly.
    The model artifact stores the feature list + training interval to prevent drift.
    """

    def __init__(self, model_path='xgb_trading_model.pkl'):
        with open(model_path, 'rb') as f:
            artifact = pickle.load(f)

        if isinstance(artifact, dict):
            self.model           = artifact['model']
            self.feature_columns = artifact['features']
            self.interval        = artifact.get('interval', '1h')
        else:
            # Legacy bare-model fallback
            self.model           = artifact
            self.feature_columns = ['SMA_20', 'RSI', 'BB_Width', 'MACD_diff', 'Volume']
            self.interval        = '1h'

        print(f"[SignalEngine] Loaded: {len(self.feature_columns)} features | interval={self.interval}")

    def compute_features(self, df: pd.DataFrame) -> dict:
        """
        Compute all model features from a raw OHLCV DataFrame.
        Returns the last row's feature values as a dict.

        Mirrors model_trainer.add_features() — any change there must be
        reflected here too.
        """
        close  = df['Close'].astype(float)
        high   = df['High'].astype(float)
        low    = df['Low'].astype(float)
        volume = df['Volume'].astype(float)

        # Price momentum returns
        ret1  = close.pct_change(1)
        ret3  = close.pct_change(3)
        ret6  = close.pct_change(6)
        ret24 = close.pct_change(24)

        # RSI
        rsi14 = RSIIndicator(close=close, window=14).rsi()

        # EMA cross ratio
        ema9      = EMAIndicator(close=close, window=9).ema_indicator()
        ema21     = EMAIndicator(close=close, window=21).ema_indicator()
        ema_ratio = ema9 / ema21

        # MACD histogram
        macd_diff = MACD(close=close).macd_diff()

        # ATR as % of price
        atr     = AverageTrueRange(high=high, low=low, close=close, window=14).average_true_range()
        atr_pct = atr / close

        # Bollinger %B
        bb      = BollingerBands(close=close, window=20, window_dev=2)
        bb_pctb = bb.bollinger_pband()

        # Relative volume
        vol_ratio = volume / volume.rolling(window=10).mean()

        return {
            'Return_1'    : float(ret1.iloc[-1]),
            'Return_3'    : float(ret3.iloc[-1]),
            'Return_6'    : float(ret6.iloc[-1]),
            'Return_24'   : float(ret24.iloc[-1]),
            'RSI_14'      : float(rsi14.iloc[-1]),
            'EMA_ratio'   : float(ema_ratio.iloc[-1]),
            'MACD_diff'   : float(macd_diff.iloc[-1]),
            'ATR_pct'     : float(atr_pct.iloc[-1]),
            'BB_PctB'     : float(bb_pctb.iloc[-1]),
            'Volume_ratio': float(vol_ratio.iloc[-1]),
        }

    def get_signal(self, df: pd.DataFrame) -> int:
        """
        Returns 1 (BUY) or 0 (SELL/HOLD) given recent OHLCV candles.
        Use get_signal_proba() to check confidence before acting.
        """
        features = self.compute_features(df)
        row = pd.DataFrame([features])[self.feature_columns]
        return int(self.model.predict(row)[0])

    def get_signal_proba(self, df: pd.DataFrame) -> float:
        """
        Returns the model's BUY confidence as a probability (0.0 – 1.0).
        Recommended: only act if proba > 0.55 (set in main.py as SIGNAL_CONFIDENCE_THRESHOLD).
        """
        features = self.compute_features(df)
        row = pd.DataFrame([features])[self.feature_columns]
        proba = self.model.predict_proba(row)
        return float(proba[0][1])