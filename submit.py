from typing import Dict, List, Any
from datamodel import Listing, Observation, Order, OrderDepth, ProsperityEncoder, Symbol, Trade, TradingState
import json
import math  # Add to top of the file if not already present

####risk controlls major boost implement in simple

class Trader:
    def run(self, state: TradingState) -> Dict[str, List[Order]]:
        result = {}
        position = state.position  # Dictionary of current positions
        realized_pnl_tracker = {}
        spread_multipliers = {
            "KELP": 0.7,
            "RAINFOREST_RESIN": 0.8,
            "SQUID_INK": 0.5,
        }
        for product in state.order_depths.keys():
            order_depth: OrderDepth = state.order_depths[product]
            orders: List[Order] = []

            # Skip empty books
            if not order_depth.buy_orders or not order_depth.sell_orders:
                continue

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

            # --- 2. Dynamic spread adjustment ---

            raw_spread = best_ask - best_bid
            spread = max(1, raw_spread * spread_multipliers.get(product, 0.8))

            # --- 3. Inventory management using non-linear penalty (tanh) ---
            nlim = True
            current_pos = position.get(product, 0)
            inventory_adjustors = {
                "KELP": 0.02,
                "RAINFOREST_RESIN": 0.03,
                "SQUID_INK": 0.02,
            }
            inv_adj_strength = inventory_adjustors.get(product, 0.05)
            inventory_adjustment = (-math.tanh(current_pos / 50) if nlim else -1 )* spread * inv_adj_strength

            # --- 1. Adaptive Inventory Lean ---
            if current_pos > 0:
                bid_skew = -0.1 * spread
                ask_skew = 0.15 * spread
            elif current_pos < 0:
                bid_skew = 0.15 * spread
                ask_skew = -0.1 * spread
            else:
                bid_skew = ask_skew = 0

            # --- 4. Market imbalance awareness ---

            imbalance_checker = True
            imbalance = (abs(best_bid_volume) - abs(best_ask_volume)) / (
                abs(best_bid_volume) + abs(best_ask_volume)
            )
            imbalance_boost = imbalance * 0.2 * spread  # tunable

            # --- 4.5. Trend detection (based on recent price change) ---
            trend_boost = 0
            if len(state.market_trades.get(product, [])) >= 2:
                recent_trades = state.market_trades[product][-2:]
                price_diff = recent_trades[-1].price - recent_trades[-2].price
                trend_boost = 0.1 * price_diff  # Tunable

            # --- 3. Multi-timeframe Trend Detection ---
            long_trend_boost = 0
            recent_trades = state.market_trades.get(product, [])
            if len(recent_trades) >= 5:
                prices = [t.price for t in recent_trades[-5:]]
                deltas = [j - i for i, j in zip(prices[:-1], prices[1:])]
                avg_delta = sum(deltas) / len(deltas)
                long_trend_boost = 0.05 * avg_delta  # Tunable

            trend_boost += long_trend_boost

            # --- 4. Microstructure Alpha (aggression signals) ---
            micro_alpha = 0
            if len(state.market_trades.get(product, [])) >= 3:
                trades = state.market_trades[product][-3:]
                if trades[-1].price > trades[-2].price > trades[-3].price:
                    micro_alpha += 0.2 * spread
                elif trades[-1].price < trades[-2].price < trades[-3].price:
                    micro_alpha -= 0.2 * spread
            trend_boost += micro_alpha

            # --- 6. Volatility filtering: skip trades if spread too tight ---
            if raw_spread < 1:
                continue

            # --- 5. Final bid/ask price calculation ---
            bid_price = fair_value - spread / 2 + inventory_adjustment + (imbalance_boost if imbalance_checker else 0) + trend_boost + bid_skew
            ask_price = fair_value + spread / 2 + inventory_adjustment + (imbalance_boost if imbalance_checker else 0) + trend_boost + ask_skew



            # --- 2. Order Book Pressure Detection ---
            depth_range = 2  # Consider +/-2 ticks from best
            buy_pressure = sum(qty for price, qty in order_depth.buy_orders.items() if price >= best_bid - depth_range)
            sell_pressure = sum(qty for price, qty in order_depth.sell_orders.items() if price <= best_ask + depth_range)
            pressure_imbalance = (buy_pressure - abs(sell_pressure)) / max(1, buy_pressure + abs(sell_pressure))

            # --- 6. Dynamic order sizing based on spread ---
            base_volume = 5
            volatility_multiplier = min(2.2, spread/3)
            inv_impact = 1 - abs(current_pos / 20)
            size_multiplier = max(0.5, inv_impact)
            bid_volume = max(1, int(base_volume * volatility_multiplier * size_multiplier * (1 + 0.3 * pressure_imbalance)))
            ask_volume = max(1, int(base_volume * volatility_multiplier * size_multiplier * (1 - 0.3 * pressure_imbalance)))

            # --- 7. Risk controls ---
            max_position = 20
            projected_bid_pos = current_pos + bid_volume
            projected_ask_pos = current_pos - ask_volume

            if abs(projected_bid_pos) > max_position:
                bid_volume = max(0, max_position - abs(current_pos))
            if abs(projected_ask_pos) > max_position:
                ask_volume = max(0, max_position - abs(current_pos))

            # --- 8. Additional risk control: daily loss cap (active logic) ---
            max_daily_loss = -1000  # Cap the losses
            mid_price = (best_bid + best_ask) / 2
            unrealized_pnl = current_pos * (fair_value - mid_price)  # crude estimate
            if unrealized_pnl < max_daily_loss:
                continue
            
            # --- 9. Realized PnL tracking ---
            own_trades = state.own_trades.get(product, [])
            for trade in own_trades:
                # PnL = (sell price - avg cost) * quantity
                if product not in realized_pnl_tracker:
                    realized_pnl_tracker[product] = 0
                if current_pos != 0:
                    direction = 1 if trade.quantity < 0 else -1  # Selling is profit if long, buying is loss if short
                    realized_pnl_tracker[product] += direction * trade.price * abs(trade.quantity)


            orders.append(Order(product, int(bid_price), bid_volume))
            orders.append(Order(product, int(ask_price), -ask_volume))

            result[product] = orders

        traderData = f"IMPROVED"
        conversions = 1


        return result, conversions, traderData
