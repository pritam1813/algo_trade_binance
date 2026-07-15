import asyncio
import ccxt.async_support as ccxt
import os
import time
import pandas as pd
from ta.volatility import AverageTrueRange
from dotenv import load_dotenv

# Custom Modules
from signal_engine import SignalEngine
from risk_manager import RiskManager

load_dotenv()

# Minimum model confidence to act on a BUY signal (0.55 = filter out weak calls)
SIGNAL_CONFIDENCE_THRESHOLD = 0.55

# How many candles to fetch for indicator calculation.
# Minimum safe value = 60:
#   MACD needs EMA-26 + 9-bar signal line = 35 warm-up bars
#   Return_24 needs 24 bars
#   BB/ATR need 20/14 bars
#   60 gives a comfortable buffer so .iloc[-1] is never NaN.
CANDLE_LOOKBACK = 60


class TradingBot:
    def __init__(self):
        # 1. Initializing Exchange Connection (Binance Testnet Demo)
        self.exchange = ccxt.binance({
            'apiKey': os.getenv('BINANCE_TESTNET_API_KEY'),
            'secret': os.getenv('BINANCE_TESTNET_SECRET_KEY'),
            'enableRateLimit': True,
            'options': {'defaultType': 'future'}
        })
        self.exchange.enable_demo_trading(True)

        # 2. Initializing AI Signal Engine
        self.ai_engine = SignalEngine(model_path='xgb_trading_model.pkl')

        # 3. Initializing Risk Management (2% risk, 10% max drawdown, 2x leverage)
        self.risk_desk = RiskManager(max_risk_per_trade=0.02, max_drawdown=0.10, max_leverage=2)

        # State variables
        self.symbol = 'BTC/USDT'
        self.peak_balance = 0.0

        # Position tracking — track if we currently hold an open long position
        self.open_position_size = 0.0   # in BTC
        self.open_entry_price = 0.0
        self.open_stop_loss = 0.0

    async def fetch_ohlcv_df(self):
        """
        Fetches recent OHLCV candles as a DataFrame.
        The SignalEngine computes all features internally from this DataFrame,
        so there is no manual feature calculation here — no risk of drift.
        Returns (current_price, ohlcv_df, atr_value).
        """
        ohlcv = await self.exchange.fetch_ohlcv(self.symbol, timeframe='1h', limit=CANDLE_LOOKBACK)
        df = pd.DataFrame(ohlcv, columns=['timestamp', 'Open', 'High', 'Low', 'Close', 'Volume'])
        df[['Open', 'High', 'Low', 'Close', 'Volume']] = df[['Open', 'High', 'Low', 'Close', 'Volume']].astype(float)

        current_price = float(df['Close'].iloc[-1])

        # ATR for dynamic stop-loss sizing (computed here, not a model feature)
        atr = AverageTrueRange(
            high=df['High'], low=df['Low'], close=df['Close'], window=14
        ).average_true_range().iloc[-1]

        return current_price, df, float(atr)

    async def has_open_position(self) -> bool:
        """Check whether we actually have an open futures position on the exchange."""
        try:
            positions = await self.exchange.fetch_positions([self.symbol])
            for pos in positions:
                if abs(float(pos.get('contracts', 0) or 0)) > 0:
                    return True
        except Exception as e:
            print(f"[WARN] Could not fetch positions: {e}")
        return False

    async def close_position(self, current_price: float):
        """Close any open long position with a market sell."""
        if self.open_position_size <= 0:
            return
        print(f"\n[EXIT] Closing long position of {self.open_position_size:.6f} BTC at ~${current_price:.2f}")
        try:
            order = await self.exchange.create_order(
                symbol=self.symbol,
                type='market',
                side='sell',
                amount=self.open_position_size,
                params={'reduceOnly': True}
            )
            print(f"[EXIT SUCCESS] Close order ID: {order['id']}")
        except Exception as e:
            print(f"[ERROR] Failed to close position: {e}")
        finally:
            # Reset state regardless — avoid double-close attempts
            self.open_position_size = 0.0
            self.open_entry_price = 0.0
            self.open_stop_loss = 0.0

    async def execute_trade(self, trade_plan):
        """Sends the approved BUY payload to the exchange and places protective orders."""
        size = trade_plan['size']
        stop_loss = trade_plan['stop_loss']
        take_profit = trade_plan['take_profit']
        print(f"\n[EXECUTION] Placing BUY order for {size:.6f} {self.symbol}...")

        try:
            # Market Entry Order
            order = await self.exchange.create_order(
                symbol=self.symbol,
                type='market',
                side='buy',
                amount=size
            )
            print(f"[SUCCESS] Entry Order ID: {order['id']}")

            # Stop-Loss (protective sell stop)
            sl_order = await self.exchange.create_order(
                symbol=self.symbol,
                type='stop_market',
                side='sell',
                amount=size,
                params={'stopPrice': stop_loss, 'reduceOnly': True}
            )
            print(f"[PROTECTION] Stop-Loss order set at ${stop_loss:.2f}")

            # Take-Profit (limit sell above entry)
            tp_order = await self.exchange.create_order(
                symbol=self.symbol,
                type='take_profit_market',
                side='sell',
                amount=size,
                params={'stopPrice': take_profit, 'reduceOnly': True}
            )
            print(f"[TARGET] Take-Profit order set at ${take_profit:.2f}")

            # Record position state locally
            self.open_position_size = size
            self.open_entry_price = trade_plan['entry_price']
            self.open_stop_loss = stop_loss

        except Exception as e:
            print(f"[ERROR] Trade execution failed: {e}")

    async def run(self):
        print("=" * 50)
        print(" BTC/USDT Algo Trading Bot — Starting Up")
        print("=" * 50)

        # Fetch initial balance to anchor drawdown tracking
        balance_data = await self.exchange.fetch_balance()
        self.peak_balance = float(balance_data['USDT']['total'])
        print(f"Initial Account Balance: ${self.peak_balance:.2f}\n")

        try:
            while True:
                loop_start = time.time()

                # --- Step 1: Fetch Balance & Market Data ---
                current_balance_data = await self.exchange.fetch_balance()
                current_balance = float(current_balance_data['USDT']['total'])

                # Update high-water mark
                if current_balance > self.peak_balance:
                    self.peak_balance = current_balance

                current_price, ohlcv_df, atr = await self.fetch_ohlcv_df()
                print(
                    f"[{time.strftime('%H:%M:%S')}] BTC: ${current_price:,.2f} | "
                    f"Balance: ${current_balance:.2f} | ATR: ${atr:.2f}"
                )

                # --- Step 2: Check if we already hold a position ---
                holding = await self.has_open_position()

                # --- Step 3: Get AI Signal + Confidence ---
                ai_signal = self.ai_engine.get_signal(ohlcv_df)
                confidence = self.ai_engine.get_signal_proba(ohlcv_df)
                signal_label = "BUY" if ai_signal == 1 else "SELL/HOLD"
                print(f"           AI Signal: {signal_label}  (confidence: {confidence:.1%})")

                # --- Step 4: Act on Signal ---
                if holding:
                    # Exit if AI flips to SELL while we are long
                    if ai_signal == 0:
                        print("[SIGNAL] AI says SELL. Closing open long position.")
                        await self.close_position(current_price)
                        await asyncio.sleep(10)
                    else:
                        print("           Holding existing position.")
                else:
                    # Only enter if confidence clears the threshold — filters weak signals
                    if ai_signal == 1 and confidence < SIGNAL_CONFIDENCE_THRESHOLD:
                        print(f"           BUY signal too weak ({confidence:.1%} < {SIGNAL_CONFIDENCE_THRESHOLD:.0%}). Skipping.")
                        await asyncio.sleep(5)
                        continue

                    # Dynamic stop-loss: 2× ATR below entry (adapts to volatility)
                    dynamic_stop_loss  = current_price - (2 * atr)
                    # Take-profit: 3× ATR above entry → 1.5:1 reward/risk ratio
                    dynamic_take_profit = current_price + (3 * atr)

                    trade_plan = self.risk_desk.evaluate_trade(
                        ai_signal=ai_signal,
                        entry_price=current_price,
                        stop_loss_price=dynamic_stop_loss,
                        current_balance=current_balance,
                        peak_balance=self.peak_balance
                    )

                    if trade_plan['status'] == 'APPROVED':
                        trade_plan['take_profit'] = dynamic_take_profit
                        print(
                            f"[RISK APPROVED] Size={trade_plan['size']:.6f} BTC | "
                            f"SL=${dynamic_stop_loss:.2f} | TP=${dynamic_take_profit:.2f}"
                        )
                        await self.execute_trade(trade_plan)
                        # Pause heavily after opening a trade to let the market breathe
                        await asyncio.sleep(60)
                        continue  # skip the standard 5-second throttle

                    elif trade_plan['status'] == 'REJECTED':
                        print(f"[RISK REJECTED] {trade_plan['reason']}")
                    else:
                        print(f"           Waiting for a BUY signal...")

                # Standard loop throttle to avoid rate-limit bans
                await asyncio.sleep(5)

        except asyncio.CancelledError:
            print("\nEngine shutdown sequence initiated.")
        except KeyboardInterrupt:
            print("\nKeyboard interrupt — shutting down.")
        finally:
            print("Closing exchange connection...")
            await self.exchange.close()


if __name__ == "__main__":
    bot = TradingBot()
    asyncio.run(bot.run())