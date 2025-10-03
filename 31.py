from typing import Dict, List, Any
from datamodel import Listing, Observation, Order, OrderDepth, ProsperityEncoder, Symbol, Trade, TradingState
import json
import numpy as np
from collections import defaultdict
import math

ROLLING_WINDOW = 10  # Rolling average window size

class Trader:
    def __init__(self):
        self.history = { 
            "RAINFOREST_RESIN": [], 
            "KELP": [], 
            "SQUID_INK": []
        }

    def calculate_moving_average(self, prices, period=ROLLING_WINDOW):
        return np.mean(prices[-period:]) if len(prices) >= period else np.mean(prices)

    def calculate_volatility(self, prices, period=ROLLING_WINDOW):
        return np.std(prices[-period:]) if len(prices) >= period else np.std(prices)

    def calculate_z_score(self, price, avg_price, volatility):
        return (price - avg_price) / volatility if volatility != 0 else 0

    def get_mid(self, product, order_depths):
        depth = order_depths.get(product)
        if not depth or not depth.buy_orders or not depth.sell_orders:
            return 0
        return (max(depth.buy_orders) + min(depth.sell_orders)) / 2

    def run(self, state: TradingState):
        result = {}


        # 🧠 Load or initialize rolling price history for basket components
        if state.traderData:
            try:
                rolling_price_history = json.loads(state.traderData)
            except:
                rolling_price_history = defaultdict(list)
        else:
            rolling_price_history = defaultdict(list)

        recent_avg_prices = {}
        for product in ["CROISSANTS", "JAMS", "DJEMBES"]:
            orders = []
            order_depth = state.order_depths[product]
            depth = state.order_depths.get(product)
            if not depth or not depth.buy_orders or not depth.sell_orders:
                continue

            best_bid = max(depth.buy_orders)
            best_ask = min(depth.sell_orders)
            mid_price = (best_bid + best_ask) / 2

            rolling_price_history.setdefault(product, []).append(mid_price)
            if len(rolling_price_history[product]) > ROLLING_WINDOW:
                rolling_price_history[product].pop(0)

            recent_avg_prices[product] = np.mean(rolling_price_history[product])


            if len(order_depth.sell_orders) > 0:
                best_ask = int(min(order_depth.sell_orders))
                ask_volume = int(order_depth.sell_orders[best_ask])
                if best_ask < mid_price * 0.98:
                    orders.append(Order(product, best_ask, min(10, -ask_volume)))

            if len(order_depth.buy_orders) > 0:
                best_bid = int(max(order_depth.buy_orders))
                bid_volume = int(order_depth.buy_orders[best_bid])
                if best_bid > mid_price * 1.02:
                    orders.append(Order(product, best_bid, -min(10, bid_volume)))

        for product in state.order_depths:
            orders = []
            order_depth = state.order_depths[product]
            # --- Handle historical logic for KELP, SQUID_INK, RAINFOREST_RESIN ---
            if product in self.history:
                depth = order_depth
                if not depth or not depth.buy_orders or not depth.sell_orders:
                    continue

                best_bid = max(depth.buy_orders)
                best_ask = min(depth.sell_orders)
                mid_price = (best_bid + best_ask) / 2

                self.history[product].append(mid_price)
                moving_avg = self.calculate_moving_average(self.history[product])
                volatility = self.calculate_volatility(self.history[product])
                z_score = self.calculate_z_score(mid_price, moving_avg, volatility)

                if product == "SQUID_INK":
                    if z_score > 2:
                        orders.append(Order(product, best_bid, -1))  # Sell
                    elif z_score < -2:
                        orders.append(Order(product, best_ask, 1))  # Buy

                elif product == "KELP":
                    if z_score > 1.4:
                        orders.append(Order(product, best_bid, -1))
                    elif z_score < -1.4:
                        orders.append(Order(product, best_ask, 1))

                elif product == "RAINFOREST_RESIN":
                    if len(order_depth.sell_orders) > 0:
                        ask_price, ask_volume = list(order_depth.sell_orders.items())[0]
                        if int(ask_price) < moving_avg:
                            orders.append(Order(product, int(ask_price), -int(ask_volume)))
                    if len(order_depth.buy_orders) > 0:
                        bid_price, bid_volume = list(order_depth.buy_orders.items())[0]
                        if int(bid_price) > moving_avg:
                            orders.append(Order(product, int(bid_price), -int(bid_volume)))

            # --- Mean Reversion Strategy for CROISSANTS, JAMS, DJEMBES ---
            # if product in recent_avg_prices:
            #     avg = recent_avg_prices[product]

            #     if len(order_depth.sell_orders) > 0:
            #         best_ask = int(min(order_depth.sell_orders))
            #         ask_volume = int(order_depth.sell_orders[best_ask])
            #         if best_ask < avg * 0.98:
            #             orders.append(Order(product, best_ask, min(10, -ask_volume)))

            #     if len(order_depth.buy_orders) > 0:
            #         best_bid = int(max(order_depth.buy_orders))
            #         bid_volume = int(order_depth.buy_orders[best_bid])
            #         if best_bid > avg * 1.02:
            #             orders.append(Order(product, best_bid, -min(10, bid_volume)))

            # --- Basket Arbitrage ---
            croissants_mid = self.get_mid("CROISSANTS", state.order_depths)
            jams_mid = self.get_mid("JAMS", state.order_depths)
            djembes_mid = self.get_mid("DJEMBES", state.order_depths)

            basket1_fair = 6 * croissants_mid + 3 * jams_mid + djembes_mid
            basket2_fair = 4 * croissants_mid + 2 * jams_mid

            if product == "PICNIC_BASKET1":
                if order_depth.sell_orders:
                    ask = int(min(order_depth.sell_orders))
                    if ask < basket1_fair * 0.97:
                        orders.append(Order(product, ask, 1))
                if order_depth.buy_orders:
                    bid = int(max(order_depth.buy_orders))
                    if bid > basket1_fair * 1.03:
                        orders.append(Order(product, bid, -1))

            if product == "PICNIC_BASKET2":
                if order_depth.sell_orders:
                    ask = int(min(order_depth.sell_orders))
                    if ask < basket2_fair * 0.97:
                        orders.append(Order(product, ask, 1))
                if order_depth.buy_orders:
                    bid = int(max(order_depth.buy_orders))
                    if bid > basket2_fair * 1.03:
                        orders.append(Order(product, bid, -1))

            if orders:
                result[product] = orders

        traderData = json.dumps(rolling_price_history)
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