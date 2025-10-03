from typing import Dict, List, Any
from datamodel import Listing, Observation, Order, OrderDepth, ProsperityEncoder, Symbol, Trade, TradingState
import json
import math  # Add to top of the file if not already present
import math
import numpy as np
from typing import Dict, List, Tuple

# Assuming that these classes/interfaces are defined elsewhere:
# class TradingState:
#     position: Dict[str, int]
#     order_depths: Dict[str, OrderDepth]
#     market_trades: Dict[str, List[MarketTrade]]
#     own_trades: Dict[str, List[Trade]]
#     # Additional data for vouchers:
#     underlying_prices: Dict[str, float]   # for example: {"VOLCANIC_ROCK":  ... }
#     time_to_expiry: Dict[str, float]        # product->time (in years)
#
# class OrderDepth:
#     buy_orders: Dict[int, int]
#     sell_orders: Dict[int, int]
#
# class Order:
#     def __init__(self, product: str, price: int, quantity: int):
#         self.product = product
#         self.price = price
#         self.quantity = quantity
#
# class MarketTrade:
#     price: int
#
# class Trade:
#     price: int
#     quantity: int
#
# class Logger:
#     @staticmethod
#     def flush(state, result, conversions, traderData):
#         pass
#
# logger = Logger()

def black_scholes_call_price(S: float, K: float, T: float, sigma: float) -> float:
    """
    Black-Scholes call option price (with zero risk-free rate).
    S : Underlying price
    K : Strike price
    T : Time to expiry (in years)
    sigma: volatility
    """
    if T <= 0 or sigma <= 0:
        return max(S - K, 0)
    d1 = (math.log(S / K) + 0.5 * sigma ** 2 * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    N_d1 = 0.5 * (1 + math.erf(d1 / math.sqrt(2)))
    N_d2 = 0.5 * (1 + math.erf(d2 / math.sqrt(2)))
    return S * N_d1 - K * N_d2

def implied_volatility(S: float, K: float, T: float, market_price: float, 
                       tol: float = 1e-4, max_iter: int = 100) -> float:
    """
    Compute the implied volatility using the Newton-Raphson method.
    Assumes a European call option with zero risk-free rate.
    (This function is only meaningful for prices within the theoretical range.)
    """
    sigma = 0.2  # initial guess  
    for i in range(max_iter):
        price = black_scholes_call_price(S, K, T, sigma)
        diff = price - market_price
        if abs(diff) < tol:
            return sigma
        if T <= 0:
            return sigma
        d1 = (math.log(S / K) + 0.5 * sigma ** 2 * T) / (sigma * math.sqrt(T))
        vega = S * math.sqrt(T) * (1 / math.sqrt(2 * math.pi)) * math.exp(-0.5 * d1 * d1)
        if vega == 0:
            break
        sigma = sigma - diff / vega
        if sigma <= 0:
            sigma = tol
    return sigma

def fit_parabola(points: List[Tuple[float, float]]) -> Tuple[float, float, float]:
    """
    Fit a quadratic curve (v = a*m^2 + b*m + c) to a set of (m, v) points.
    Returns coefficients (a, b, c).
    """
    m_vals = [p[0] for p in points]
    v_vals = [p[1] for p in points]
    coeffs = np.polyfit(m_vals, v_vals, 2)
    a, b, c = coeffs[0], coeffs[1], coeffs[2]
    return a, b, c

class Trader:
    def run(self, state: 'TradingState') -> Tuple[Dict[str, List['Order']], int, str]:
        result = {}
        position = state.position  # Current positions by product
        realized_pnl_tracker = {}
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
        # Collect (m, implied_vol) points for voucher products
        voucher_iv_data = []
        voucher_products = {
            'VOLCANIC_ROCK_VOUCHER_9500',
            'VOLCANIC_ROCK_VOUCHER_9750',
            'VOLCANIC_ROCK_VOUCHER_10000',
            'VOLCANIC_ROCK_VOUCHER_10250',
            'VOLCANIC_ROCK_VOUCHER_10500'
        }
        
        for product in state.order_depths.keys():
            orders: List['Order'] = []
            market_trades = state.market_trades.get(product, [])
            order_depth = state.order_depths[product]
        
            # Skip if the book is empty
            if not order_depth.buy_orders or not order_depth.sell_orders:
                continue
            
            best_bid = max(order_depth.buy_orders.keys())
            best_ask = min(order_depth.sell_orders.keys())
            best_bid_volume = order_depth.buy_orders[best_bid]
            best_ask_volume = order_depth.sell_orders[best_ask]
            
            # --- 1. Fair Value Estimation (VWAP-like using the top three levels) ---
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

            # --- 2. Dynamic Spread Adjustment ---
            raw_spread = best_ask - best_bid
            volatility = (best_ask - best_bid) / fair_value if fair_value else 0
            spread_multiplier = max(1, spread_multipliers.get(product, 0.8) * volatility)
            spread = max(1, raw_spread * spread_multiplier)
            
            # --- 3. Market Imbalance Awareness ---
            imbalance = (abs(best_bid_volume) - abs(best_ask_volume)) / (abs(best_bid_volume) + abs(best_ask_volume))
            imbalance_boost = imbalance * 0.2 * spread
            
            # --- 4. Inventory Management and Adaptive Lean ---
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
            
            if current_pos > 0:
                bid_skew = -0.1 * spread
                ask_skew = 0.15 * spread
            elif current_pos < 0:
                bid_skew = 0.15 * spread
                ask_skew = -0.1 * spread
            else:
                bid_skew = ask_skew = 0

            # --- 5. Trend and Microstructure Signals ---
            trend_boost = 0
            if len(market_trades) >= 2:
                price_diff = market_trades[-1].price - market_trades[-2].price
                trend_boost = 0.3 * price_diff  
                if product in ["PICNIC_BASKET1", "PICNIC_BASKET2"]:
                    trend_boost = 0.5 * price_diff
            if len(market_trades) >= 5:
                prices = [t.price for t in market_trades[-5:]]
                deltas = [j - i for i, j in zip(prices[:-1], prices[1:])]
                trend_boost += 0.2 * (sum(deltas) / len(deltas))
            if len(market_trades) >= 3:
                trades = market_trades[-3:]
                if trades[-1].price > trades[-2].price > trades[-3].price:
                    trend_boost += 0.5 * spread
                elif trades[-1].price < trades[-2].price < trades[-3].price:
                    trend_boost -= 0.5 * spread
            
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
                'VOLCANIC_ROCK_VOUCHER_10000': 200,
                'VOLCANIC_ROCK_VOUCHER_10250': 200,
                'VOLCANIC_ROCK_VOUCHER_10500': 200
            }

            '''-----------------min_edge_checking--------------------'''
            # min_edge = 1.5  # Tunable
            # projected_edge = abs(imbalance_boost + trend_boost + inventory_adjustment)
            # if projected_edge < min_edge and product in ["JAMS", "DJEMBES", "PICNIC_BASKET1", "PICNIC_BASKET2"]:
            #     #logger.print("Skipping", product, "due to low edge:", projected_edge)
            #     continue


            # --- 6. Volatility Filtering ---
            if raw_spread < 1:
                continue

            # --- 7. Final Bid/Ask Price Calculation ---
            bid_price = fair_value - spread / 2 + inventory_adjustment + imbalance_boost + trend_boost + bid_skew
            ask_price = fair_value + spread / 2 + inventory_adjustment + imbalance_boost + trend_boost + ask_skew

            # --- 8. Order Book Pressure and Dynamic Order Sizing ---
            depth_range = 2  
            buy_pressure = sum(qty for price, qty in order_depth.buy_orders.items() if price >= best_bid - depth_range)
            sell_pressure = sum(qty for price, qty in order_depth.sell_orders.items() if price <= best_ask + depth_range)
            pressure_imbalance = (buy_pressure - abs(sell_pressure)) / max(1, buy_pressure + abs(sell_pressure))
            

            base_volume = max_position.get(product, 50)/5
            volatility_multiplier = max(2, spread / 3)
            pressure_multiplier = max(1, 1 + 0.5 * pressure_imbalance)
            inv_impact = 1 - abs(current_pos / max_position.get(product,50))
            size_multiplier = max(0.5, inv_impact)
            bid_volume = max(1, int(base_volume * volatility_multiplier * size_multiplier * pressure_multiplier * (1 + 0.3 * pressure_imbalance)))
            ask_volume = max(1, int(base_volume * volatility_multiplier * size_multiplier * pressure_multiplier * (1 - 0.3 * pressure_imbalance)))
            
            projected_bid_pos = current_pos + bid_volume
            projected_ask_pos = current_pos - ask_volume
            if abs(projected_bid_pos) > max_position.get(product, 50):
                bid_volume = max(0, max_position.get(product, 50) - abs(current_pos))
            if abs(projected_ask_pos) > max_position.get(product, 50):
                ask_volume = max(0, max_position.get(product, 50) - abs(current_pos))
            
            total_profit = sum(realized_pnl_tracker.values())
            if total_profit < 10000:
                max_daily_loss = -500  
            else:
                max_daily_loss = -1000
            mid_price = (best_bid + best_ask) / 2
            unrealized_pnl = current_pos * (fair_value - mid_price)
            if unrealized_pnl < max_daily_loss:
                continue

            # --- 9. Advanced Voucher IV Processing for VOLCANIC_ROCK Vouchers ---
            if product in voucher_products:
                # Extract the strike price from product name.
                try:
                    K = float(product.split('_')[-1])
                except Exception:
                    K = fair_value

                # Use the underlying price for VOLCANIC_ROCK from state
                if hasattr(state, "underlying_prices") and "VOLCANIC_ROCK" in state.underlying_prices:
                    S = state.underlying_prices["VOLCANIC_ROCK"]
                else:
                    S = fair_value

                # Get time-to-expiry (in years) for this voucher.
                if hasattr(state, "time_to_expiry") and product in state.time_to_expiry:
                    TTE = state.time_to_expiry[product]
                else:
                    TTE = 7 / 365.0  # Assuming 7 days left converted to years

                # Here’s the key change:
                # If the underlying price S is below the strike K, we are deep out-of-the-money.
                # In that case the Black–Scholes model would yield a near-zero price, and the
                # implied volatility calculation would try to compensate excessively.
                # We bypass IV calculation here by simply using a fallback (default) volatility.
                if S < K:
                    iv = 0.2
                    try:
                        m_value = math.log(K / S) / math.sqrt(TTE)
                    except Exception:
                        m_value = 0
                else:
                    try:
                        m_value = math.log(K / S) / math.sqrt(TTE)
                    except Exception:
                        m_value = 0
                    voucher_market_price = fair_value
                    # Enforce that the voucher price should be within theoretical bounds:
                    lower_bound = max(S - K, 0)
                    upper_bound = S
                    if voucher_market_price < lower_bound or voucher_market_price > upper_bound:
                        iv = 0.2  # Fallback
                    else:
                        iv = implied_volatility(S, K, TTE, voucher_market_price)
                
                voucher_iv_data.append((m_value, iv))
                if len(voucher_iv_data) >= 3:
                    a, b, c = fit_parabola(voucher_iv_data)
                    base_iv = c  # The fitted IV at m = 0 (base IV)
                    iv_diff = iv - base_iv
                    scale_factor = 10  # Tunable
                    bid_price += -iv_diff * scale_factor
                    ask_price += -iv_diff * scale_factor
                    # Optionally, log: logger.print(f"{product} m={m_value:.2f}, iv={iv:.3f}, base_iv={base_iv:.3f}")

            # --- 10. Realized PnL Tracking ---
            own_trades = state.own_trades.get(product, [])
            for trade in own_trades:
                if product not in realized_pnl_tracker:
                    realized_pnl_tracker[product] = 0
                if current_pos != 0:
                    direction = 1 if trade.quantity < 0 else -1
                    realized_pnl_tracker[product] += direction * trade.price * abs(trade.quantity)
            
            orders.append(Order(product, int(bid_price), bid_volume))
            orders.append(Order(product, int(ask_price), -ask_volume))
            result[product] = orders
        
        traderData = "IMPROVED with VOLCANIC_ROCK voucher IV fitting"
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