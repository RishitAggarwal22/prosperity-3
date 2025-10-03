from typing import Dict, List, Any
from datamodel import Listing, Observation, Order, OrderDepth, ProsperityEncoder, Symbol, Trade, TradingState
import json
import math  # Add to top of the file if not already present
import math
import numpy as np  # Using numpy instead of statistics

class Trader:
    def run(self, state: TradingState) -> Dict[str, List[Order]]:
        result = {}
        position = state.position  # Dictionary of current positions
        realized_pnl_tracker = {}
        #non_profitable_products = set()
        spread_multipliers = {
            "KELP": 1.1,
            "RAINFOREST_RESIN": 1.1,
            "SQUID_INK": 0.9,
            "CROISSANTS": 1.2,
            "DJEMBES": 1.2,
            "JAMS": 1.1,
            "PICNIC_BASKET1": 0.7,
            "PICNIC_BASKET2": 0.7,
        }
        for product in state.order_depths.keys():
            orders: List[Order] = []
            market_trades = state.market_trades.get(product, [])
            order_depth: OrderDepth = state.order_depths[product]

            # Skip empty books
            if not order_depth.buy_orders or not order_depth.sell_orders:
                continue

            # --- Profitability Filter ---
            # if product in non_profitable_products:
            #     #logger.print(f"Skipping {product} due to consistent non-profitability")
            #     continue

            best_bid = max(order_depth.buy_orders.keys())
            best_ask = min(order_depth.sell_orders.keys())

            best_bid_volume = order_depth.buy_orders[best_bid]
            best_ask_volume = order_depth.sell_orders[best_ask]

            # --- 1. Improved fair value using top-of-book volume weighting ---
            fair_value = 0
            total_val = 0
            total_qty = 0
            for price, qty in sorted(order_depth.buy_orders.items(), reverse=True)[:3]:
                total_val += price * abs(qty)
                total_qty += abs(qty)
            for price, qty in sorted(order_depth.sell_orders.items())[:3]:
                total_val += price * abs(qty)
                total_qty += abs(qty)
            if total_qty > 0:
                fair_value = total_val / total_qty
            else:
                fair_value = (best_bid + best_ask) / 2

            #logger.print("Fair value (VWAP-like) for", product, ":", fair_value)

            # --- 2. Dynamic spread adjustment ---
            raw_spread = best_ask - best_bid
            volatility = (best_ask - best_bid) / fair_value  # Simplified volatility calculation
            spread_multiplier = max(1, spread_multipliers.get(product, 0.8) * volatility)
            spread = max(1, raw_spread * spread_multiplier)

            # --- 4. Market imbalance awareness ---
            imbalance_checker = True
            imbalance = (abs(best_bid_volume) - abs(best_ask_volume)) / (
                abs(best_bid_volume) + abs(best_ask_volume)
            )
            imbalance_boost = imbalance * 0.2 * spread  # tunable

            # --- 3. Inventory management using non-linear penalty (tanh) ---
            nlim = True
            current_pos = position.get(product, 0)
            inventory_adjustors = {
                "KELP": 0.003,
                "RAINFOREST_RESIN": 0.0,
                "SQUID_INK": 0.005,
                "CROISSANTS": 0.01,
                "DJEMBES": 0.01,
                "JAMS": 0.006,
                "PICNIC_BASKET1": 0.01,
                "PICNIC_BASKET2": 0.01,
            }
            inv_adj_strength = inventory_adjustors.get(product, 0.05)
            inventory_penalty_multiplier = 1 + (realized_pnl_tracker.get(product, 0) / 10000)
            inventory_adjustment = (-math.tanh(current_pos / 30) * inventory_penalty_multiplier) * spread * inv_adj_strength

            # --- 1. Adaptive Inventory Lean ---
            if current_pos > 0:
                bid_skew = -0.1 * spread
                ask_skew = 0.15 * spread
            elif current_pos < 0:
                bid_skew = 0.15 * spread
                ask_skew = -0.1 * spread
            else:
                bid_skew = ask_skew = 0

            # --- 4.5. Trend detection (based on recent price change) ---
            trend_boost = 0
            if len(market_trades) >= 2:
                recent_trades = market_trades[-2:]
                price_diff = recent_trades[-1].price - recent_trades[-2].price
                trend_boost = 0.3 * price_diff  # Tunable
                if product in ["PICNIC_BASKET1", "PICNIC_BASKET2"]:
                    trend_boost = 0.5 * price_diff

            # --- 6.1 Edge threshold (skip trades with insufficient edge) ---
            min_edge = 1.5  # Tunable
            projected_edge = abs(imbalance_boost + trend_boost + inventory_adjustment)
            if projected_edge < min_edge and product in ["JAMS", "DJEMBES", "PICNIC_BASKET1", "PICNIC_BASKET2"]:
                #logger.print("Skipping", product, "due to low edge:", projected_edge)
                continue

            # --- 3. Multi-timeframe Trend Detection ---
            long_trend_boost = 0
            if len(market_trades) >= 5:
                prices = [t.price for t in market_trades[-5:]]
                deltas = [j - i for i, j in zip(prices[:-1], prices[1:])]
                avg_delta = sum(deltas) / len(deltas)
                long_trend_boost = 0.2 * avg_delta  # Tunable

            trend_boost += long_trend_boost

            # --- 4. Microstructure Alpha (aggression signals) ---
            micro_alpha = 0
            if len(market_trades) >= 3:
                trades = market_trades[-3:]
                if trades[-1].price > trades[-2].price > trades[-3].price:
                    micro_alpha += 0.5 * spread
                elif trades[-1].price < trades[-2].price < trades[-3].price:
                    micro_alpha -= 0.5 * spread
            trend_boost += micro_alpha

            # --- Additional: SQUID_INK deviation metric for reversion ---
            if product == "SQUID_INK" and len(market_trades) >= 5:
                recent_prices = np.array([t.price for t in market_trades[-5:]])
                avg_recent = np.mean(recent_prices)
                std_recent = np.std(recent_prices)  # Compute standard deviation using numpy
                deviation_metric = (fair_value - avg_recent) / std_recent if std_recent > 0 else 0
                # If fair_value is above the average, expect a downward reversion (and vice versa)
                reversion_adjustment = -0.3 * deviation_metric * spread
                trend_boost += reversion_adjustment

            # --- 6. Volatility filtering: skip trades if spread too tight ---
            if raw_spread < 1:
                continue

            # --- 5. Final bid/ask price calculation ---
            bid_price = (fair_value - spread / 2 + inventory_adjustment +
                         (imbalance_boost if imbalance_checker else 0) +
                         trend_boost + bid_skew)
            ask_price = (fair_value + spread / 2 + inventory_adjustment +
                         (imbalance_boost if imbalance_checker else 0) +
                         trend_boost + ask_skew)

            # --- 2. Order Book Pressure Detection ---
            depth_range = 2  # Consider +/-2 ticks from best
            buy_pressure = sum(qty for price, qty in order_depth.buy_orders.items() if price >= best_bid - depth_range)
            sell_pressure = sum(qty for price, qty in order_depth.sell_orders.items() if price <= best_ask + depth_range)
            pressure_imbalance = (buy_pressure - abs(sell_pressure)) / max(1, buy_pressure + abs(sell_pressure))

            # --- 6. Dynamic order sizing based on spread ---
            base_volume_map = {
                "RAINFOREST_RESIN": 9,
                "KELP": 8,
                "SQUID_INK": 7,
                "JAMS": 7,
                "PICNIC_BASKET1": 5,
                "PICNIC_BASKET2": 5,
                "CROISSANTS": 5,
                "DJEMBES": 5
            }
            base_volume = base_volume_map.get(product, 6)
            volatility_multiplier = max(2, spread / 3)  # Increasing multiplier for high volatility
            pressure_multiplier = max(1, 1 + 0.5 * pressure_imbalance)
            if product == "PICNIC_BASKET1":
                volatility_multiplier = min(volatility_multiplier, 1.8)
            inv_impact = 1 - abs(current_pos / 20)
            size_multiplier = max(0.5, inv_impact)
            bid_volume = max(1, int(base_volume * volatility_multiplier *
                                      size_multiplier * pressure_multiplier * (1 + 0.3 * pressure_imbalance)))
            ask_volume = max(1, int(base_volume * volatility_multiplier *
                                      size_multiplier * pressure_multiplier * (1 - 0.3 * pressure_imbalance)))

            # --- 7. Risk controls ---
            max_position = {
                'RAINFOREST_RESIN': 50,
                'KELP': 50,
                'SQUID_INK': 50,
                'CROISSANTS': 250,
                'JAMS': 350,
                'DJEMBES': 60,
                'PICNIC_BASKET1': 60,
                'PICNIC_BASKET2': 100,
                'VOLCANIC_ROCK': 400,
                'VOLCANIC_ROCK_VOUCHER_9500': 200,
                'VOLCANIC_ROCK_VOUCHER_9750': 200,
                'VOLCANIC_ROCK_VOUCHER_1000': 200,
                'VOLCANIC_ROCK_VOUCHER_10250': 200,
                'VOLCANIC_ROCK_VOUCHER_10500': 200
            }
            projected_bid_pos = current_pos + bid_volume
            projected_ask_pos = current_pos - ask_volume

            if abs(projected_bid_pos) > max_position.get(product, 50):
                bid_volume = max(0, max_position.get(product, 50) - abs(current_pos))
            if abs(projected_ask_pos) > max_position.get(product, 50):
                ask_volume = max(0, max_position.get(product, 50) - abs(current_pos))

            # --- 8. Additional risk control: daily loss cap (active logic) ---
            total_profit = sum(realized_pnl_tracker.values())  # Calculate total profit
            if total_profit < 10000:
                max_daily_loss = -500  # More conservative in poor performance
            else:
                max_daily_loss = -1000  # Loosen the cap during profitable streaks
            mid_price = (best_bid + best_ask) / 2
            unrealized_pnl = current_pos * (fair_value - mid_price)  # crude estimate
            if unrealized_pnl < max_daily_loss:
                #logger.print("Daily loss cap reached, halting orders for", product)
                continue

            # --- 9. Realized PnL tracking ---
            current_realized_pnl = realized_pnl_tracker.get(product, 0)
            own_trades = state.own_trades.get(product, [])
            for trade in own_trades:
                # PnL = (sell price - avg cost) * quantity
                if product not in realized_pnl_tracker:
                    realized_pnl_tracker[product] = 0
                if current_pos != 0:
                    direction = 1 if trade.quantity < 0 else -1
                    realized_pnl_tracker[product] += direction * trade.price * abs(trade.quantity)

            #logger.print(f"{product} Realized PnL: {realized_pnl_tracker.get(product, 0):.2f}")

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
            [],#self.compress_order_depths(state.order_depths),
            [],#self.compress_trades(state.own_trades),
            [],#self.compress_trades(state.market_trades),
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