from typing import Dict, List, Any
from datamodel import Listing, Observation, Order, OrderDepth, ProsperityEncoder, Symbol, Trade, TradingState
import json
import math  # Add to top of the file if not already present
import numpy as np
import math

class Trader:
    
    # Standard normal CDF approximation (using numpy)
    def norm_cdf(self, x: float) -> float:
        # Using the approximation for the standard normal CDF
        # Reference: Abramowitz and Stegun, Formula 26.2.23
        t = 1 / (1 + 0.3275911 * x)
        c0 = 0.254829592
        c1 = -0.284496736
        c2 = 1.421413741
        c3 = -1.453152027
        c4 = 1.061405429
        p = 0.3275911
        erf = 1 - (((((c4 * t + c3) * t + c2) * t + c1) * t + c0) * t)
        return 0.5 * (1 + erf)

    def black_scholes_call(self, S: float, K: float, T: float, sigma: float) -> float:
        if T <= 0:
            return max(0.0, S - K)
        
        # Calculate d1 and d2
        d1 = (math.log(S / K) + 0.5 * sigma * sigma * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        
        # Use numpy's approximation of the normal CDF
        call_price = S * self.norm_cdf(d1) - K * self.norm_cdf(d2)
        return call_price

        
    def run(self, state: TradingState):
        result: Dict[str, List[Order]] = {}

        # Determine the current market price of VOLCANIC_ROCK (the underlying asset)
        underlying = "VOLCANIC_ROCK"
        underlying_price = None
        if underlying in state.order_depths:
            depth: OrderDepth = state.order_depths[underlying]
            if depth.buy_orders and depth.sell_orders:
                best_bid = max(depth.buy_orders.keys())
                best_ask = min(depth.sell_orders.keys())
                underlying_price = (best_bid + best_ask) / 2.0
            elif depth.buy_orders:
                underlying_price = max(depth.buy_orders.keys())
            elif depth.sell_orders:
                underlying_price = min(depth.sell_orders.keys())

        # Fallback if no market data available
        if underlying_price is None:
            underlying_price = 10000.0

        # Assume fixed time-to-expiry (TTE), e.g., 7 days from round 1
        TTE = 7.0 / 365.0

        # Retrieve implied volatility (IV) from traderData, default to 0.20 if not available
        try:
            base_iv = float(state.traderData)
        except:
            base_iv = 0.20

        # --- Initialize strategies ---
        result = {}  # Results for each product

        # --- Process each product (voucher) ---
        for product, order_depth in state.order_depths.items():
            orders: List[Order] = []
            if "VOLCANIC_ROCK_VOUCHER" in product:
                # Extract strike price from the voucher product name
                try:
                    strike = int(product.split("_")[-1])
                except:
                    strike = 10000  # default strike if parsing fails

                # Calculate theoretical price using Black-Scholes
                theoretical_price = self.black_scholes_call(underlying_price, strike, TTE, base_iv)

                # --- Volatility adjustment ---
                market_volatility = base_iv  # Placeholder, ideally calculated dynamically
                risk_multiplier = 1 + (market_volatility - 0.20) * 2  # Increase risk multiplier with higher volatility

                # Calculate theoretical price adjustments based on volatility
                adjusted_theoretical_price = theoretical_price * risk_multiplier

                # --- Momentum Strategy (Greed/Conservative Sizing) ---
                if underlying_price > 10200:  # Assume a bullish trend above 10200
                    risk_multiplier *= 1.5  # More aggressive when the trend is strong
                elif underlying_price < 9800:  # Assume a bearish trend below 9800
                    risk_multiplier *= 0.7  # Less aggressive in bearish trends

                # --- Support and Resistance Strategy ---
                support_level = 10000  # Example level, could be calculated dynamically
                resistance_level = 10250  # Example level, could be calculated dynamically

                # Relaxed entry criteria
                if underlying_price > resistance_level:
                    # Sell when the price is approaching resistance, but with a 2% buffer
                    if order_depth.buy_orders:
                        best_bid = max(order_depth.buy_orders.keys())
                        volume_to_sell = min(order_depth.buy_orders[best_bid], 20)
                        if best_bid > adjusted_theoretical_price * 1.02:  # Allow a 2% premium
                            orders.append(Order(product, best_bid, -volume_to_sell))
                            logger.print(f"SELL {product}: {volume_to_sell} units at {best_bid} (theoretical = {adjusted_theoretical_price:.2f})")

                elif underlying_price < support_level:
                    # Buy when the price is near support, but with a 2% buffer
                    if order_depth.sell_orders:
                        best_ask = min(order_depth.sell_orders.keys())
                        volume_to_buy = min(order_depth.sell_orders[best_ask], 20)
                        if best_ask < adjusted_theoretical_price * 0.98:  # Allow a 2% discount
                            orders.append(Order(product, best_ask, -volume_to_buy))
                            logger.print(f"BUY {product}: {volume_to_buy} units at {best_ask} (theoretical = {adjusted_theoretical_price:.2f})")

            # Add the created orders to the result
            result[product] = orders

        # Log the results (order decisions, position changes)
        new_traderData = str(base_iv)
        conversions = 1

        logger.flush(state, result, conversions, new_traderData)
        
        return result, conversions, new_traderData




    




class Logger:
    def __init__(self) -> None:
        self.logs = ""
        self.max_log_length = 3750

    def print(self, *objects: Any, sep: str = " ", end: str = "\n") -> None:
        self.logs += sep.join(map(str, objects)) + end

    def flush(self, state: TradingState, orders: dict[Symbol, list[Order]], conversions: int, trader_data: str) -> None:
        base_length = len(
            self.to_json(
                [
                    self.compress_state(state, ""),
                    self.compress_orders(orders),
                    conversions,
                    "",
                    "",
                ]
            )
        )

        # We truncate state.traderData, trader_data, and self.logs to the same max. length to fit the log limit
        max_item_length = (self.max_log_length - base_length) // 3

        print(
            self.to_json(
                [
                    self.compress_state(state, self.truncate(state.traderData, max_item_length)),
                    self.compress_orders(orders),
                    conversions,
                    self.truncate(trader_data, max_item_length),
                    self.truncate(self.logs, max_item_length),
                ]
            )
        )

        self.logs = ""

    def compress_state(self, state: TradingState, trader_data: str) -> list[Any]:
        return [
            state.timestamp,
            trader_data,
            self.compress_listings(state.listings),
            self.compress_order_depths(state.order_depths),
            self.compress_trades(state.own_trades),
            self.compress_trades(state.market_trades),
            state.position,
            self.compress_observations(state.observations),
        ]

    def compress_listings(self, listings: dict[Symbol, Listing]) -> list[list[Any]]:
        compressed = []
        for listing in listings.values():
            compressed.append([listing.symbol, listing.product, listing.denomination])

        return compressed

    def compress_order_depths(self, order_depths: dict[Symbol, OrderDepth]) -> dict[Symbol, list[Any]]:
        compressed = {}
        for symbol, order_depth in order_depths.items():
            compressed[symbol] = [order_depth.buy_orders, order_depth.sell_orders]

        return compressed

    def compress_trades(self, trades: dict[Symbol, list[Trade]]) -> list[list[Any]]:
        compressed = []
        for arr in trades.values():
            for trade in arr:
                compressed.append(
                    [
                        trade.symbol,
                        trade.price,
                        trade.quantity,
                        trade.buyer,
                        trade.seller,
                        trade.timestamp,
                    ]
                )

        return compressed

    def compress_observations(self, observations: Observation) -> list[Any]:
        conversion_observations = {}
        for product, observation in observations.conversionObservations.items():
            conversion_observations[product] = [
                observation.bidPrice,
                observation.askPrice,
                observation.transportFees,
                observation.exportTariff,
                observation.importTariff,
                observation.sugarPrice,
                observation.sunlightIndex,
            ]

        return [observations.plainValueObservations, conversion_observations]

    def compress_orders(self, orders: dict[Symbol, list[Order]]) -> list[list[Any]]:
        compressed = []
        for arr in orders.values():
            for order in arr:
                compressed.append([order.symbol, order.price, order.quantity])

        return compressed

    def to_json(self, value: Any) -> str:
        return json.dumps(value, cls=ProsperityEncoder, separators=(",", ":"))

    def truncate(self, value: str, max_length: int) -> str:
        if len(value) <= max_length:
            return value

        return value[: max_length - 3] + "..."



logger = Logger()