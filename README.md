# Binance ML Futures Trading Bot

An asynchronous, machine learning-driven algorithmic trading bot for Binance Futures. This project utilizes an XGBoost classification model to predict short-term price movements and executes trades completely autonomously. 

Built with robust risk management, the bot dynamically sizes positions and sets Stop-Loss/Take-Profit levels based on market volatility (ATR) while enforcing maximum drawdown limits.

## Features

- **XGBoost ML Engine**: Predictive model trained on hourly OHLCV data to classify highly probable trade setups based on momentum, volatility, and trend indicators.
- **Dynamic Risk Management**: Automatically calculates position sizes risking no more than 2% of capital per trade. Protects against sudden market crashes with a hard 10% maximum drawdown limit.
- **Volatility-Adjusted Orders**: Sets dynamic Stop-Loss and Take-Profit bounds based on the Average True Range (ATR).
- **Asynchronous Execution**: High-performance I/O operations using `asyncio` and `ccxt` async support, ensuring zero blocking during market data fetching or order placement.
- **Feature Parity**: Strict coupling between training feature engineering (`model_trainer.py`) and live inference (`signal_engine.py`) to prevent data leakage and concept drift.
- **Testnet Ready**: Configured by default to run on the Binance Futures Testnet, ensuring safe strategy validation before risking real capital.

## Architecture & Project Structure

- `main.py`: The entry point for the live trading bot. Manages the asynchronous loop, fetches live candle data, requests signals, and executes protective market orders.
- `model_trainer.py`: Data pipeline and training script. Fetches historical data via `yfinance`, computes technical indicators, and trains the XGBoost model. Saves the artifact to `xgb_trading_model.pkl`.
- `signal_engine.py`: Inference engine. Loads the `.pkl` model and cleanly computes the exact same feature set on live exchange data to generate trade probabilities.
- `risk_manager.py`: The risk desk. Handles ATR-based position sizing and strictly enforces account-wide drawdown limits.
- `sandbox_test.py`: Environment for offline simulation and component testing.

## Technical Indicators Used

The ML model uses the following `ta` library indicators as features:
- **Momentum**: 1, 3, 6, and 24-period returns.
- **Trend**: EMA (9/21) Cross Ratios, MACD Histogram.
- **Volatility**: Average True Range (ATR) %, Bollinger Bands %B.
- **Volume**: Relative Volume Spikes.

## Prerequisites

- Python 3.8+
- Binance Testnet API Keys (or Live API Keys)

### Libraries
```bash
pip install pandas ccxt ta python-dotenv xgboost scikit-learn yfinance numpy
```

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repository-url>
   cd algo_trade_binance
   ```

2. **Configure Environment Variables:**
   Create a `.env` file in the root directory and add your Binance Testnet credentials:
   ```env
   BINANCE_TESTNET_API_KEY=your_api_key_here
   BINANCE_TESTNET_SECRET_KEY=your_secret_key_here
   ```

3. **Train the Model:**
   Before running the bot, you must generate the model artifact. Run the training script:
   ```bash
   python model_trainer.py
   ```
   This will download historical data, train the XGBoost model, and output `xgb_trading_model.pkl`.

4. **Run the Live Bot:**
   Start the asynchronous trading engine:
   ```bash
   python main.py
   ```

## Disclaimer

This project is for educational and portfolio demonstration purposes only. Algorithmic trading carries significant financial risk. Always test thoroughly on a demo account before risking real capital.

## License

MIT License
