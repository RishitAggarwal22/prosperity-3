from typing import Dict, List, Any
from datamodel import Listing, Observation, Order, OrderDepth, ProsperityEncoder, Symbol, Trade, TradingState
import json



class Trader:
    def run(self, state: TradingState) -> Dict[str, List[Order]]:
        result = {}
        position = state.position  # Dictionary of current positions
        spread_multipliers = {
            "KELP": 0.7,
            "RAINFOREST_RESIN": 0.8,
            "SQUID_INK": 0.5,
        }
        for product in state.order_depths.keys():
            order_depth: OrderDepth = state.order_depths[product]
            orders: List[Order] = []

            best_bid = max(order_depth.buy_orders.keys())
            best_ask = min(order_depth.sell_orders.keys())
            fair_value = (best_bid + best_ask) / 2
            
            if product == "SQUID_INK":
                # Pattern detection using moving average
                recent_trades = state.market_trades.get(product, [])
                if len(recent_trades) > 25:
                    prices = [t.price for t in recent_trades[-25:]]
                    ma = sum(prices[-20:]) / 20
                    std_dev = sum((p - ma) ** 2 for p in prices[-20:]) / 20
                    std_dev = std_dev ** 0.5
                    current_price = prices[-1]

                    trend_boost = 0
                    if current_price > ma + std_dev:
                        trend_boost = -0.2 * spread  # likely a peak, sell bias
                    elif current_price < ma - std_dev:
                        trend_boost = 0.2 * spread  # likely a dip, buy bias
                    fair_value += trend_boost

            fair_ask = best_ask

            logger.print("Fair ask for", product, ":", fair_ask)

            # Dynamic spread based on current bid/ask spread
            raw_spread = best_ask - best_bid
            spread = max(1, raw_spread * spread_multipliers.get(product,0.8))

            # Inventory management
            current_pos = position.get(product, 0)
            inventory_adjustors = {
                "KELP": 0.02,
                "RAINFOREST_RESIN": 0.03,
                "SQUID_INK": 0.02,
            }
            inventory_adjustment = -inventory_adjustors.get(product,0.05) * current_pos  # Adjust price based on position

            bid_price = fair_value - spread / 2 + inventory_adjustment
            ask_price = fair_value + spread / 2 + inventory_adjustment


            ''' why more bid then ask profitable???'''
            #ask_volume = min(10, 50 - current_pos)
            ask_volume = 2
            #bid_volume = min(10, current_pos + 50)
            bid_volume = 7

            orders.append(Order(product, int(bid_price), bid_volume))
            orders.append(Order(product, int(ask_price), -ask_volume))

            result[product] = orders

        traderData = f"IMPROVED"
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