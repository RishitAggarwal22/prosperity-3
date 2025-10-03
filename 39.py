from typing import Dict, List, Any
from datamodel import Listing, Observation, Order, OrderDepth, ProsperityEncoder, Symbol, Trade, TradingState
import json
import math  # Add to top of the file if not already present
import numpy as np

class Trader:
    def __init__(self):
        self.history = { 
            "Rainforest Resin": [], 
            "Kelp": [], 
            "Squid Ink": [],
            "Croissants": [],
            "Jams": [],
            "Djembe": []
        }

    def calculate_moving_average(self, prices, period=20):
        """Calculate moving average"""
        if len(prices) < period:
            return np.mean(prices)
        return np.mean(prices[-period:])

    def calculate_volatility(self, prices, period=20):
        """Calculate rolling volatility (standard deviation)"""
        if len(prices) < period:
            return np.std(prices)
        return np.std(prices[-period:])

    def calculate_z_score(self, price, avg_price, volatility):
        """Calculate Z-score for mean reversion strategy"""
        return (price - avg_price) / volatility if volatility != 0 else 0

    def run(self, state: TradingState):
        result = {}
        
        # Track individual product history (e.g., Croissants, Jams, Djembe)
        for product in state.order_depths:
            order_depth = state.order_depths[product]
            orders = []

            if product not in self.history:
                self.history[product] = []

            # Record current prices in history
            # Access the appropriate product value from plainValueObservations
            if product in state.observations.plainValueObservations:
                current_price = state.observations.plainValueObservations[product]

                # Record the price
                self.history[product].append(current_price)

                # Calculate moving average and volatility
                moving_avg = self.calculate_moving_average(self.history[product])
                volatility = self.calculate_volatility(self.history[product])

                # Z-score for mean reversion
                z_score = self.calculate_z_score(current_price, moving_avg, volatility)

                # Strategy for Squid Ink (mean reversion strategy)
                if product == "Squid Ink":
                    if z_score > 2:  # If the price is high (potential for reversion)
                        orders.append(Order(product, current_price, -1))  # Sell 1 unit
                    elif z_score < -2:  # If the price is low (potential for reversion)
                        orders.append(Order(product, current_price, 1))  # Buy 1 unit

                # Strategy for Kelp (mean reversion with larger volatility)
                if product == "Kelp":
                    if z_score > 1:  # If the price is high (potential for reversion)
                        orders.append(Order(product, current_price, -1))  # Sell 1 unit
                    elif z_score < -1:  # If the price is low (potential for reversion)
                        orders.append(Order(product, current_price, 1))  # Buy 1 unit

                # Strategy for Rainforest Resin (stable, buy/sell within limits)
                if product == "Rainforest Resin":
                    if len(order_depth.sell_orders) != 0:
                        best_ask, best_ask_amount = list(order_depth.sell_orders.items())[0]
                        if best_ask < moving_avg:  # Buy if price is below the moving average
                            orders.append(Order(product, best_ask, -best_ask_amount))
                    if len(order_depth.buy_orders) != 0:
                        best_bid, best_bid_amount = list(order_depth.buy_orders.items())[0]
                        if best_bid > moving_avg:  # Sell if price is above the moving average
                            orders.append(Order(product, best_bid, -best_bid_amount))

                # Strategy for Croissants, Jams, Djembe
                if product == "Croissants" or product == "Jams" or product == "Djembe":
                    if len(order_depth.sell_orders) != 0:
                        best_ask, best_ask_amount = list(order_depth.sell_orders.items())[0]
                        if best_ask < moving_avg:  # Buy if price is below the moving average
                            orders.append(Order(product, best_ask, -best_ask_amount))
                    if len(order_depth.buy_orders) != 0:
                        best_bid, best_bid_amount = list(order_depth.buy_orders.items())[0]
                        if best_bid > moving_avg:  # Sell if price is above the moving average
                            orders.append(Order(product, best_bid, -best_bid_amount))

                # Strategy for Picnic Baskets
                if product == "PICNIC_BASKET1":
                    # Check if we can trade PICNIC_BASKET1 (have enough Croissants, Jams, Djembe)
                    if state.order_depths["Croissants"].get(moving_avg, 0) >= 6 and state.order_depths["Jams"].get(moving_avg, 0) >= 3 and state.order_depths["Djembe"].get(moving_avg, 0) >= 1:
                        orders.append(Order(product, moving_avg, -1))  # Buy or sell 1 basket

                if product == "PICNIC_BASKET2":
                    # Check if we can trade PICNIC_BASKET2 (have enough Croissants, Jams)
                    if state.order_depths["Croissants"].get(moving_avg, 0) >= 4 and state.order_depths["Jams"].get(moving_avg, 0) >= 2:
                        orders.append(Order(product, moving_avg, -1))  # Buy or sell 1 basket

            result[product] = orders

        # String value holding Trader state data required
        traderData = "Up"

        conversions = 1
        logger.flush(state, result, conversions, traderData)
        return result, conversions, traderData






    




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