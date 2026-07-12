import asyncio
import ccxt.async_support as ccxt
import os
import time
from dotenv import load_dotenv

# Custom Modules
from signal_engine import SignalEngine
from risk_manager import RiskManager

load_dotenv()


class TradingBot:
    def __init__(self):
        # 1. Initializing Exchange Connection (Binance Testnet)
        self.exchange = ccxt.binance({
            'apiKey': os.getenv('BINANCE_TESTNET_API_KEY'),
            'secret': os.getenv('BINANCE_TESTNET_SECRET_KEY'),
            'enableRateLimit': True,
            'options': {'defaultType': 'future'}
        })
        self.exchange.enable_demo_trading(True)

        # 2. Initializing AI Signal
        self.ai_engine = SignalEngine(model_path='xgb_trading_model.pkl')

        # 3. Initializing Risk Management (2% risk, 10% max drawdown, 2x leverage)
        self.risk_desk = RiskManager(max_risk_per_trade=0.02, max_drawdown=0.10, max_leverage=2)

        # State variables
        self.symbol = 'BTC/USDT'
        self.peak_balance = 0.0

    async def fetch_latest_data(self):
        """Fetches the latest ticker price and mock feature calculation."""
        ticker = await self.exchange.fetch_ticker(self.symbol)
        current_price = ticker['last']

        live_features = {
            'SMA_20': current_price * 0.99,
            'RSI': 45.5,
            'BB_Width': 0.05,
            'MACD_diff': 12.5,
            'Volume': 1500.0
        }
        return current_price, live_features

    async def execute_trade(self, trade_plan):
        """Sends the approved payload to the exchange."""
        print(f"\n[EXECUTION] Placing {trade_plan['action']} order for {trade_plan['size']} {self.symbol}...")
        try:
            # Market Order
            order = await self.exchange.create_order(
                symbol=self.symbol,
                type='market',
                side='buy' if trade_plan['action'] == 'BUY' else 'sell',
                amount=trade_plan['size']
            )
            print(f"[SUCCESS] Order ID: {order['id']}")

            # Stop-Loss Order instantly
            stop_order = await self.exchange.create_order(
                symbol=self.symbol,
                type='stop_market',
                side='sell' if trade_plan['action'] == 'BUY' else 'buy',
                amount=trade_plan['size'],
                params={'stopPrice': trade_plan['stop_loss']}
            )
            print(f"[PROTECTION] Stop-Loss set at {trade_plan['stop_loss']}")

        except Exception as e:
            print(f"[ERROR] Trade execution failed: {e}")

    async def run(self):
        print("Starting Trades...")

        # Initial peak balance for drawdown calculations
        balance_data = await self.exchange.fetch_balance()
        self.peak_balance = float(balance_data['USDT']['total'])
        print(f"Initial Account Balance: ${self.peak_balance:.2f}\n")

        try:
            while True:
                # Step 1: Fetching Live Market
                current_balance_data = await self.exchange.fetch_balance()
                current_balance = float(current_balance_data['USDT']['total'])

                # Updating peak balance if we are making money
                if current_balance > self.peak_balance:
                    self.peak_balance = current_balance

                current_price, live_features = await self.fetch_latest_data()
                print(
                    f"[{time.strftime('%H:%M:%S')}] BTC Price: ${current_price:.2f} | Balance: ${current_balance:.2f}")

                # Step 2: Asking the AI for a prediction
                ai_signal = self.ai_engine.get_signal(live_features)

                # Simulated Stop-Loss logic (e.g., placing stop-loss 4% below current price)
                dynamic_stop_loss = current_price * 0.96

                # Step 3: Run the AI signal through the Risk Gatekeeper
                trade_plan = self.risk_desk.evaluate_trade(
                    ai_signal=ai_signal,
                    entry_price=current_price,
                    stop_loss_price=dynamic_stop_loss,
                    current_balance=current_balance,
                    peak_balance=self.peak_balance
                )

                # Step 4: Execute if approved
                if trade_plan['status'] == 'APPROVED':
                    print(f"[RISK APPROVED] Allocating {trade_plan['size']} BTC.")
                    await self.execute_trade(trade_plan)

                    # Pause heavily after a trade to prevent algorithmic looping
                    await asyncio.sleep(60)
                else:
                    # Ignore or Reject - log it and move on
                    pass

                    # Throttle the loop to prevent rate-limit bans from the exchange
                await asyncio.sleep(5)

        except asyncio.CancelledError:
            print("Engine shutdown sequence initiated.")
        finally:
            await self.exchange.close()


if __name__ == "__main__":
    bot = TradingBot()
    # Run the asynchronous loop
    asyncio.run(bot.run())