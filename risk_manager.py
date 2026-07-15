class RiskManager:
    """
    Acts as the gatekeeper between the AI Signal Engine and the Execution Engine.
    Ensures no trade violates predefined financial risk parameters.
    """

    def __init__(self, max_risk_per_trade=0.02, max_drawdown=0.10, max_leverage=2, min_balance=10.0):
        self.max_risk_per_trade = max_risk_per_trade  # E.g., 2% risk limit per trade
        self.max_drawdown = max_drawdown              # E.g., 10% maximum drawdown
        self.max_leverage = max_leverage              # Maximum allowed leverage
        self.min_balance = min_balance                # Minimum account balance to allow any trade

    def check_global_drawdown(self, current_balance: float, peak_balance: float) -> tuple:
        """
        Calculates if the portfolio has dropped below the critical threshold.
        Returns (is_safe: bool, message: str).
        """
        # Bug fix: invalid peak_balance must BLOCK trading, not silently pass it.
        if peak_balance <= 0:
            return False, "REJECTED: Invalid peak balance — cannot calculate drawdown."

        # Guard against trading on near-empty accounts
        if current_balance < self.min_balance:
            return False, f"REJECTED: Balance ${current_balance:.2f} is below minimum threshold ${self.min_balance:.2f}."

        drawdown = (peak_balance - current_balance) / peak_balance

        if drawdown >= self.max_drawdown:
            return False, f"CRITICAL: Drawdown of {drawdown * 100:.2f}% exceeds {self.max_drawdown * 100}% limit. Trading halted."

        return True, f"Drawdown OK ({drawdown * 100:.2f}%)."

    def calculate_position_size(self, account_balance: float, entry_price: float, stop_loss_price: float) -> float:
        """
        Calculates exactly how much of the asset to buy based on the 2% risk rule.
        """
        # 1. How much money are we willing to lose on this trade?
        capital_at_risk = account_balance * self.max_risk_per_trade

        # 2. What is the price difference between entry and stop loss?
        risk_per_unit = abs(entry_price - stop_loss_price)

        if risk_per_unit == 0:
            print("Error: Entry price and Stop Loss cannot be identical.")
            return 0.0

        # 3. Calculate ideal size (Capital at Risk / Risk per unit)
        ideal_size = capital_at_risk / risk_per_unit

        # 4. Cap the size based on maximum allowed leverage
        max_purchasing_power = account_balance * self.max_leverage
        max_size_allowed = max_purchasing_power / entry_price

        # Return the smaller of the two sizes
        final_size = min(ideal_size, max_size_allowed)
        return final_size

    def evaluate_trade(self, ai_signal: int, entry_price: float, stop_loss_price: float,
                       current_balance: float, peak_balance: float) -> dict:
        """
        The main gatekeeper function. Validates the AI signal against risk rules.
        Returns a dictionary containing the final verdict and execution details.
        """
        # Step 1: Check Global Kill Switch
        is_safe, drawdown_msg = self.check_global_drawdown(current_balance, peak_balance)
        if not is_safe:
            return {"status": "REJECTED", "reason": drawdown_msg, "size": 0.0}

        # Step 2: Check AI Signal (Assuming 1 is BUY, 0 is HOLD/SELL)
        if ai_signal != 1:
            return {"status": "IGNORED", "reason": "AI did not produce a BUY signal.", "size": 0.0}

        # Step 3: Calculate Safe Position Size
        safe_size = self.calculate_position_size(current_balance, entry_price, stop_loss_price)

        if safe_size <= 0:
            return {"status": "REJECTED", "reason": "Calculated position size is zero or negative.", "size": 0.0}

        # Step 4: Approve Trade
        return {
            "status": "APPROVED",
            "action": "BUY",
            "size": safe_size,
            "entry_price": entry_price,
            "stop_loss": stop_loss_price,
            "capital_required": safe_size * entry_price
        }


# ==========================================
# UNIT TESTS & SIMULATION
# ==========================================
if __name__ == "__main__":
    # Initialize our Risk Manager (2% risk per trade, 10% max drawdown, 2x leverage, $10 min balance)
    risk_desk = RiskManager(max_risk_per_trade=0.02, max_drawdown=0.10, max_leverage=2, min_balance=10.0)

    print("--- SCENARIO 1: Normal AI Buy Signal ---")
    # Balance: $10,000. BTC Price: $50,000. Stop Loss: $48,000
    trade_1 = risk_desk.evaluate_trade(ai_signal=1, entry_price=50000, stop_loss_price=48000,
                                       current_balance=10000, peak_balance=10000)
    print(trade_1)

    print("\n--- SCENARIO 2: High Volatility (Wider Stop Loss) ---")
    # Same balance, but stop loss is much further away ($40,000). The engine should buy LESS BTC.
    trade_2 = risk_desk.evaluate_trade(ai_signal=1, entry_price=50000, stop_loss_price=40000,
                                       current_balance=10000, peak_balance=10000)
    print(trade_2)

    print("\n--- SCENARIO 3: Global Kill Switch Triggered ---")
    # The AI wants to buy, but our balance dropped from $10,000 to $8,500 (15% drop).
    # This exceeds our 10% drawdown limit. The trade MUST be rejected.
    trade_3 = risk_desk.evaluate_trade(ai_signal=1, entry_price=50000, stop_loss_price=49000,
                                       current_balance=8500, peak_balance=10000)
    print(trade_3)