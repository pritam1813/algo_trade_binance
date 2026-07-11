from typing import Optional

from binance_common.configuration import ConfigurationRestAPI
from binance_common.constants import DERIVATIVES_TRADING_USDS_FUTURES_REST_API_DEMO_URL
from binance_sdk_derivatives_trading_usds_futures.derivatives_trading_usds_futures import DerivativesTradingUsdsFutures
from binance_sdk_derivatives_trading_usds_futures.rest_api.models import  FuturesAccountBalanceV3Response, SymbolPriceTickerV2Response, NewOrderSideEnum
import logging
import os
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
configuration = ConfigurationRestAPI(api_key=os.getenv('BINANCE_TESTNET_API_KEY'), api_secret=os.getenv('BINANCE_TESTNET_SECRET_KEY'), base_path=DERIVATIVES_TRADING_USDS_FUTURES_REST_API_DEMO_URL)

client = DerivativesTradingUsdsFutures(config_rest_api=configuration)

def run_sandbox_test():
    try:
        # Current Balance
        response = client.rest_api.futures_account_balance_v3()
        data: FuturesAccountBalanceV3Response = response.data()
        asset = "USDT"
        balance = next((b for b in data if b.asset == asset), None)
        print(f"Available USDT Margin: {balance.available_balance}")

        # Fetch market ticker
        response = client.rest_api.symbol_price_ticker_v2('BTCUSDT')
        ticker:SymbolPriceTickerV2Response = response.data()
        print(f"Current BTC/USDT Price: {ticker.actual_instance.price}")

        # Place Market Order
        response = client.rest_api.new_order(
            symbol='BTCUSDT',
            side=NewOrderSideEnum['BUY'],
            type='MARKET',
            quantity=float(0.01)
        )
        order = response.data()
        print("Order placed successfully!")
        print(f"Order ID: {order.order_id}")
    except Exception as e:
        logging.error(f"exchange_information() error: {e}")


if __name__ == "__main__":
    run_sandbox_test()