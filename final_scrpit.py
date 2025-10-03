from datamodel import OrderDepth, UserId, TradingState, Order, ProsperityEncoder, Observation, ConversionObservation
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
import math
import jsonpickle
from enum import IntEnum
from collections import deque
from datamodel import OrderDepth, UserId, TradingState, Order, ProsperityEncoder, Observation, ConversionObservation,Listing, Symbol, Trade
from typing import Dict, List, Any, Optional, Tuple
import json

# Define constants for position limits
POSITION_LIMITS = {
    "RAINFOREST_RESIN": 50,
    "KELP": 50,
    "SQUID_INK": 50,
    "CROISSANTS": 250,
    "JAMS": 350,
    "DJEMBES": 60,
    "PICNIC_BASKET1": 60,
    "PICNIC_BASKET2": 100,
    "VOLCANIC_ROCK": 400,
    "VOLCANIC_ROCK_VOUCHER_9500": 200,
    "VOLCANIC_ROCK_VOUCHER_9750": 200,
    "VOLCANIC_ROCK_VOUCHER_10000": 200,
    "VOLCANIC_ROCK_VOUCHER_10250": 200,
    "VOLCANIC_ROCK_VOUCHER_10500": 200,
    "MAGNIFICENT_MACARONS": 75,
}

# Signal enum for trend following strategies
class Signal(IntEnum):
    NEUTRAL = 0
    SHORT = 1
    LONG = 2

# Black-Scholes Helper Functions (assuming r=0)
def norm_cdf(x):
    return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

def norm_pdf(x):
    return math.exp(-x*x/2.0) / math.sqrt(2*math.pi)

def black_scholes_call_price(S, K, T, sigma):
    if sigma <= 0 or T <= 0: return max(0, S - K) # Intrinsic value at expiry or if no volatility/time
    d1 = (math.log(S / K) + (0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    price = (S * norm_cdf(d1) - K * norm_cdf(d2))
    return price

def black_scholes_vega(S, K, T, sigma):
     if sigma <= 0 or T <= 0: return 0
     d1 = (math.log(S / K) + (0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
     vega = S * norm_pdf(d1) * math.sqrt(T)
     return vega

def implied_volatility(target_price, S, K, T, initial_guess=0.5, max_iter=100, tolerance=1e-5):
    """Calculate implied volatility using Newton-Raphson method."""
    sigma = initial_guess
    for _ in range(max_iter):
        price = black_scholes_call_price(S, K, T, sigma)
        vega = black_scholes_vega(S, K, T, sigma)

        if vega < tolerance: # Avoid division by zero/small numbers
            return sigma 

        diff = price - target_price
        if abs(diff) < tolerance:
            return sigma

        sigma = sigma - diff / vega
        sigma = max(1e-5, sigma) # Ensure sigma is positive

    return sigma

# Abstract strategy class (inspired by paste.txt)
class Strategy:
    def __init__(self, symbol: str, limit: int):
        self.symbol = symbol
        self.limit = limit
        self.orders = []
        self.conversions = 0

    def get_mid_price(self, state: TradingState, symbol: str) -> float | None:
        if symbol not in state.order_depths or not state.order_depths[symbol].buy_orders or not state.order_depths[symbol].sell_orders:
            return None
        
        order_depth = state.order_depths[symbol]
        best_ask = min(order_depth.sell_orders.keys())
        best_bid = max(order_depth.buy_orders.keys())
        return (best_ask + best_bid) / 2.0
    
    def run(self, state: TradingState) -> Tuple[List[Order], int]:
        self.orders = []
        self.conversions = 0
        
        self.act(state)
        
        return self.orders, self.conversions
    
    def act(self, state: TradingState) -> None:
        """Must be implemented by subclasses"""
        pass
    
    def buy(self, price: int, quantity: int) -> None:
        self.orders.append(Order(self.symbol, price, quantity))

    def sell(self, price: int, quantity: int) -> None:
        self.orders.append(Order(self.symbol, price, -quantity))

    def convert(self, amount: int) -> None:
        self.conversions += amount
        
    def save(self) -> Any:
        """Return state to save"""
        return None
        
    def load(self, data: Any) -> None:
        """Load saved state"""
        pass

# Market Making Strategy from paste.txt
class MarketMakingStrategy(Strategy):
    def __init__(self, symbol: str, limit: int):
        super().__init__(symbol, limit)
        self.window = deque()
        self.window_size = 10

    def get_true_value(self, state: TradingState) -> int:
        """Return fair value/theoretical price. Must be implemented by subclasses."""
        raise NotImplementedError()

    def act(self, state: TradingState) -> None:
        true_value = self.get_true_value(state)
        
        if self.symbol not in state.order_depths:
            return
            
        order_depth = state.order_depths[self.symbol]
        buy_orders = sorted(order_depth.buy_orders.items(), reverse=True) if order_depth.buy_orders else []
        sell_orders = sorted(order_depth.sell_orders.items()) if order_depth.sell_orders else []
        
        if not buy_orders or not sell_orders:
            return

        position = state.position.get(self.symbol, 0)
        to_buy = self.limit - position
        to_sell = self.limit + position

        # Keep track of if we're hitting limits
        self.window.append(abs(position) == self.limit)
        if len(self.window) > self.window_size:
            self.window.popleft()

        # Different liquidation strategies
        soft_liquidate = len(self.window) == self.window_size and sum(self.window) >= self.window_size / 2 and self.window[-1]
        hard_liquidate = len(self.window) == self.window_size and all(self.window)

        # Adjust prices based on position
        max_buy_price = true_value - 1 if position > self.limit * 0.5 else true_value
        min_sell_price = true_value + 1 if position < self.limit * -0.5 else true_value

        # Try to hit existing orders first
        for price, volume in sell_orders:
            if to_buy > 0 and price <= max_buy_price:
                quantity = min(to_buy, -volume)
                self.buy(price, quantity)
                to_buy -= quantity

        # If we're consistently hitting limits, be more aggressive about liquidation
        if to_buy > 0 and hard_liquidate:
            quantity = to_buy // 2
            self.buy(true_value, quantity)
            to_buy -= quantity

        if to_buy > 0 and soft_liquidate:
            quantity = to_buy // 2
            self.buy(true_value - 2, quantity)
            to_buy -= quantity

        # Normal market making: place competitive orders
        if to_buy > 0:
            popular_buy_price = max(buy_orders, key=lambda tup: tup[1])[0] if buy_orders else max_buy_price - 1
            price = min(max_buy_price, popular_buy_price + 1)
            self.buy(price, to_buy)

        # Similar for sell side
        for price, volume in buy_orders:
            if to_sell > 0 and price >= min_sell_price:
                quantity = min(to_sell, volume)
                self.sell(price, quantity)
                to_sell -= quantity

        if to_sell > 0 and hard_liquidate:
            quantity = to_sell // 2
            self.sell(true_value, quantity)
            to_sell -= quantity

        if to_sell > 0 and soft_liquidate:
            quantity = to_sell // 2
            self.sell(true_value + 2, quantity)
            to_sell -= quantity

        if to_sell > 0:
            popular_sell_price = min(sell_orders, key=lambda tup: tup[1])[0]
            price = max(min_sell_price, popular_sell_price - 1)
            self.sell(price, to_sell)
            
    def save(self) -> Any:
        return list(self.window)

    def load(self, data: Any) -> None:
        self.window = deque(data if data else [])

# Signal-based Strategy from paste.txt
class SignalStrategy(Strategy):
    def __init__(self, symbol: str, limit: int):
        super().__init__(symbol, limit)
        self.signal = Signal.NEUTRAL

    def get_signal(self, state: TradingState) -> Signal | None:
        """Must return a signal based on market conditions"""
        raise NotImplementedError()

    def act(self, state: TradingState) -> None:
        # Skip if no order depth available
        if self.symbol not in state.order_depths:
            return
            
        order_depth = state.order_depths[self.symbol]
        if not order_depth.buy_orders or not order_depth.sell_orders:
            return
            
        new_signal = self.get_signal(state)
        if new_signal is not None:
            self.signal = new_signal

        position = state.position.get(self.symbol, 0)

        if self.signal == Signal.NEUTRAL:
            if position < 0:
                self.buy(self.get_buy_price(order_depth), -position)
            elif position > 0:
                self.sell(self.get_sell_price(order_depth), position)
        elif self.signal == Signal.SHORT:
            self.sell(self.get_sell_price(order_depth), self.limit + position)
        elif self.signal == Signal.LONG:
            self.buy(self.get_buy_price(order_depth), self.limit - position)

    def get_buy_price(self, order_depth: OrderDepth) -> int:
        return min(order_depth.sell_orders.keys())

    def get_sell_price(self, order_depth: OrderDepth) -> int:
        return max(order_depth.buy_orders.keys())

    def save(self) -> Any:
        return self.signal.value

    def load(self, data: Any) -> None:
        try:
            self.signal = Signal(data)
        except (ValueError, TypeError):
            self.signal = Signal.NEUTRAL

# Mean Reversion Strategy
class MeanReversionStrategy(Strategy):
    def __init__(self, symbol: str, limit: int, window: int = 20, threshold: float = 1.5):
        super().__init__(symbol, limit)
        self.window = window
        self.threshold = threshold

    def act(self, state: TradingState) -> None:
        if self.symbol not in state.order_depths:
            return
        
        order_depth = state.order_depths[self.symbol]
        if not order_depth.buy_orders or not order_depth.sell_orders:
            return
        
        position = state.position.get(self.symbol, 0)
        
        # Calculate current price and moving average
        current_price = self.get_mid_price(state, self.symbol)
        
        # Skip if no history or current price
        if current_price is None:
            return
            
        # Access price history from trader_data
        # We need to decode the trader_data first since it's a string
        trader_data = {}
        if state.traderData:
            try:
                trader_data = jsonpickle.decode(state.traderData)
            except Exception:
                trader_data = {}
        
        prices = trader_data.get(f"{self.symbol}_prices", [])
        if len(prices) < self.window:
            # Not enough history
            return
            
        sma = sum(prices[-self.window:]) / self.window
        std_dev = np.std(prices[-self.window:])
        
        if std_dev == 0:
            return
            
        z_score = (current_price - sma) / std_dev
        
        # Trade based on deviation
        best_bid = max(order_depth.buy_orders.keys())
        best_ask = min(order_depth.sell_orders.keys())
        
        trade_quantity = 10  # Base quantity, can be adjusted
        
        # If price is significantly below average -> BUY
        if z_score < -self.threshold:
            buy_quantity = min(trade_quantity, self.limit - position)
            if buy_quantity > 0:
                self.buy(int(best_bid + 1), buy_quantity)
        
        # If price is significantly above average -> SELL
        elif z_score > self.threshold:
            sell_quantity = min(trade_quantity, self.limit + position)
            if sell_quantity > 0:
                self.sell(int(best_ask - 1), sell_quantity)
# Specific Strategy Implementations

# Rainforest Resin - Simple Market Making
class RainforestResinStrategy(MarketMakingStrategy):
    def get_true_value(self, state: TradingState) -> int:
        return 10000

# Kelp - Market Making
class KelpStrategy(MarketMakingStrategy):
    def get_true_value(self, state: TradingState) -> int:
        mid_price = self.get_mid_price(state, self.symbol)
        return int(mid_price) if mid_price else 10000  # Default if no price

# Squid Ink - Mean Reversion
class SquidInkStrategy(MeanReversionStrategy):
    pass  # Uses MeanReversionStrategy implementation

# Basket Arbitrage Strategy for PICNIC_BASKET1 and PICNIC_BASKET2
class BasketArbitrageStrategy(Strategy):
    def __init__(self, symbol: str, limit: int):
        super().__init__(symbol, limit)
        self.components = {
            "PICNIC_BASKET1": {"CROISSANTS": 6, "JAMS": 3, "DJEMBES": 1},
            "PICNIC_BASKET2": {"CROISSANTS": 4, "JAMS": 2}
        }
        
    def act(self, state: TradingState) -> None:
        if self.symbol not in state.order_depths:
            return
            
        # Check all required components exist
        basket_components = self.components.get(self.symbol, {})
        for component in basket_components:
            if component not in state.order_depths:
                return
                
        # Get prices
        basket_price = self.get_mid_price(state, self.symbol)
        component_prices = {}
        for component in basket_components:
            price = self.get_mid_price(state, component)
            if price is None:
                return  # Missing component price
            component_prices[component] = price
            
        # Calculate theoretical value
        theoretical_value = sum(qty * component_prices[comp] for comp, qty in basket_components.items())
        
        if basket_price is None or theoretical_value is None:
            return
            
        # Arbitrage threshold
        arb_threshold = 5
        position = state.position.get(self.symbol, 0)
        
        # Check if arbitrage opportunity exists
        diff = theoretical_value - basket_price
        arb_qty = 1  # Start conservative
        
        order_depth = state.order_depths[self.symbol]
        best_bid = max(order_depth.buy_orders.keys())
        best_ask = min(order_depth.sell_orders.keys())
        
        # Buy basket, sell components
        if diff > arb_threshold:
            can_execute = position + arb_qty <= self.limit
            for comp, qty in basket_components.items():
                comp_position = state.position.get(comp, 0)
                if comp_position - qty * arb_qty < -POSITION_LIMITS[comp]:
                    can_execute = False
                    break
                    
            if can_execute:
                self.buy(int(best_ask), arb_qty)
                # Note: This strategy still requires coordination with the main
                # algorithm to handle the component trades
                
        # Sell basket, buy components
        elif diff < -arb_threshold:
            can_execute = position - arb_qty >= -self.limit
            for comp, qty in basket_components.items():
                comp_position = state.position.get(comp, 0)
                if comp_position + qty * arb_qty > POSITION_LIMITS[comp]:
                    can_execute = False
                    break
                    
            if can_execute:
                self.sell(int(best_bid), arb_qty)
                # Same note as above

# Volcanic Rock Voucher Strategy (Option pricing strategy)
class VolcanicRockVoucherStrategy(Strategy):
    def __init__(self, symbol: str, limit: int):
        super().__init__(symbol, limit)
        self.timestamps_per_day = 1000  # Estimated timestamps per simulation day
        
    def get_strike_from_symbol(self) -> int:
        """Extract strike price from voucher symbol"""
        parts = self.symbol.split('_')
        return int(parts[-1])
        
    def act(self, state: TradingState) -> None:
        if self.symbol not in state.order_depths or "VOLCANIC_ROCK" not in state.order_depths:
            return
            
        # Skip if no orders
        order_depth = state.order_depths[self.symbol]
        if not order_depth.buy_orders or not order_depth.sell_orders:
            return
            
        # Get prices
        V_t = self.get_mid_price(state, self.symbol)  # Option price
        S_t = self.get_mid_price(state, "VOLCANIC_ROCK")  # Underlying price
        
        if V_t is None or S_t is None:
            return
            
        # Get strike
        K = self.get_strike_from_symbol()
        
        # Calculate time to expiry
        current_day_progress = (state.timestamp % self.timestamps_per_day) / self.timestamps_per_day
        current_round = (state.timestamp // self.timestamps_per_day) + 1
        days_remaining = 7.0 - (current_round - 1) - current_day_progress
        TTE = max(days_remaining / 252.0, 1e-6)  # In years
        
        # Let's check if this option is correctly priced according to Black-Scholes
        # We'll use the market implied volatility pulled from trader data if available

        trader_data = {}
        if state.traderData:
            try:
                trader_data = jsonpickle.decode(state.traderData)
            except Exception:
                pass
        base_iv = trader_data.get('base_iv', 0.2)  # Default if not available
        
        # Calculate moneyness
        TTE_days = max(days_remaining, 1e-6)
        m_t = math.log(K / S_t) / math.sqrt(TTE_days) if S_t > 0 and TTE_days > 0 else 0
        
        # Estimate IV for this strike using a basic volatility skew model
        # For simplicity, we'll assume flat volatility here, but you could implement a smile
        iv = base_iv  # This should ideally be adjusted based on moneyness
        
        # Calculate theoretical price
        theo_price = black_scholes_call_price(S_t, K, TTE, iv)
        
        # If there's a significant difference, trade
        position = state.position.get(self.symbol, 0)
        best_bid = max(order_depth.buy_orders.keys())
        best_ask = min(order_depth.sell_orders.keys())
        
        trade_threshold = 3
        trade_qty = 1
        
        # Buy if underpriced
        if theo_price - V_t > trade_threshold and position < self.limit:
            buy_qty = min(trade_qty, self.limit - position)
            self.buy(round(best_ask), buy_qty)
            
        # Sell if overpriced
        elif V_t - theo_price > trade_threshold and position > -self.limit:
            sell_qty = min(trade_qty, self.limit + position)
            self.sell(round(best_bid), sell_qty)

# Magnificent Macarons Strategy (Conversion arbitrage)
class MacaronsStrategy(Strategy):
    def act(self, state: TradingState) -> None:
        if "MAGNIFICENT_MACARONS" not in state.observations.conversionObservations:
            return
            
        if self.symbol not in state.order_depths:
            return
            
        order_depth = state.order_depths[self.symbol]
        if not order_depth.buy_orders or not order_depth.sell_orders:
            return
            
        position = state.position.get(self.symbol, 0)
        
        # Get market prices
        market_best_bid = max(order_depth.buy_orders.keys())
        market_best_ask = min(order_depth.sell_orders.keys())
        
        # Get conversion prices
        conv_obs = state.observations.conversionObservations[self.symbol]
        storage_cost_per_tick = 0.1
        
        # Effective prices including fees
        conv_buy_price = conv_obs.askPrice + conv_obs.transportFees + conv_obs.importTariff
        conv_sell_price = conv_obs.bidPrice - conv_obs.transportFees - conv_obs.exportTariff
        
        # Define arbitrage thresholds
        arb_threshold = 1.0
        conversion_limit = 10  # Max 10 per round
        
        # Opportunity: Buy conversion, sell market
        profit_opp1 = market_best_bid - conv_buy_price - storage_cost_per_tick
        if profit_opp1 > arb_threshold:
            # How much can we buy via conversion?
            conv_buy_qty = min(conversion_limit, self.limit - position)
            # How much can we sell to market?
            market_sell_qty = self.limit + position
            
            trade_qty = min(conv_buy_qty, market_sell_qty, 5)  # Conservative quantity
            
            if trade_qty > 0:
                self.convert(trade_qty)  # Buy via conversion
                self.sell(int(market_best_bid), trade_qty)  # Sell on market
                
        # Opportunity: Buy market, sell conversion
        profit_opp2 = conv_sell_price - market_best_ask
        if profit_opp2 > arb_threshold:
            # How much can we buy from market?
            market_buy_qty = self.limit - position
            # How much can we sell via conversion?
            conv_sell_qty = conversion_limit
            
            trade_qty = min(market_buy_qty, conv_sell_qty, 5)
            
            if trade_qty > 0:
                self.buy(int(market_best_ask), trade_qty)  # Buy from market
                self.convert(-trade_qty)  # Sell via conversion

class Trader:
    def __init__(self):
        # Initialize strategies for each product
        self.strategies = {
            "RAINFOREST_RESIN": RainforestResinStrategy("RAINFOREST_RESIN", POSITION_LIMITS["RAINFOREST_RESIN"]),
            "KELP": SquidInkStrategy("KELP", POSITION_LIMITS["KELP"], window=20, threshold=1),
            "VOLCANIC_ROCK" : KelpStrategy("VOLCANIC_ROCK", POSITION_LIMITS["VOLCANIC_ROCK"]),
            "SQUID_INK": SquidInkStrategy("SQUID_INK", POSITION_LIMITS["SQUID_INK"], window=20, threshold=-1),
            "PICNIC_BASKET1": BasketArbitrageStrategy("PICNIC_BASKET1", POSITION_LIMITS["PICNIC_BASKET1"]),
            "PICNIC_BASKET2": KelpStrategy("PICNIC_BASKET2", POSITION_LIMITS["PICNIC_BASKET2"]),
            "MAGNIFICENT_MACARONS": MacaronsStrategy("MAGNIFICENT_MACARONS", POSITION_LIMITS["MAGNIFICENT_MACARONS"])
        }
        
        # Add volcanic rock voucher strategies
        for symbol in [s for s in POSITION_LIMITS.keys() if s.startswith("VOLCANIC_ROCK_VOUCHER")]:
            self.strategies[symbol] = KelpStrategy(symbol, POSITION_LIMITS[symbol])
        
        # Initialize price history dict
        self.price_history = {}
        self.base_iv_history = []

    def get_mid_price(self, symbol: str, order_depth: OrderDepth) -> float | None:
        if not order_depth.sell_orders or not order_depth.buy_orders:
            return None  # Not enough liquidity to determine mid-price
        best_ask = min(order_depth.sell_orders.keys())
        best_bid = max(order_depth.buy_orders.keys())
        return (best_ask + best_bid) / 2.0

    def run(self, state: TradingState):
        # Initialize result containers
        result = {}
        conversions = 0
        
        # Deserialize traderData if it exists
        trader_data = {}
        if state.traderData:
            try:
                trader_data = jsonpickle.decode(state.traderData)
                # Load price history
                self.price_history = trader_data.get('price_history', {})
                self.base_iv_history = trader_data.get('base_iv_history', [])
                
                # Load strategy state
                for symbol, strategy in self.strategies.items():
                    if symbol in trader_data.get('strategy_state', {}):
                        strategy.load(trader_data['strategy_state'].get(symbol))
            except Exception as e:
                #print(f"Error decoding traderData: {e}")
                # Reset if error
                self.price_history = {}
                self.base_iv_history = []
                
        # Update price history
        for product, order_depth in state.order_depths.items():
            mid_price = self.get_mid_price(product, order_depth)
            if mid_price is not None:
                if product not in self.price_history:
                    self.price_history[product] = []
                self.price_history[product].append(mid_price)
                # Limit history size
                max_history = 50
                self.price_history[product] = self.price_history[product][-max_history:]
                
                # Also store as product_prices for strategy access
                trader_data[f"{product}_prices"] = self.price_history[product]
        
        # Process volcanic rock vouchers (volatility fitting)
        voucher_symbols = [s for s in state.listings if s.startswith("VOLCANIC_ROCK_VOUCHER")]
        if voucher_symbols and "VOLCANIC_ROCK" in state.order_depths:
            S_t = self.get_mid_price("VOLCANIC_ROCK", state.order_depths["VOLCANIC_ROCK"])
            
            # Timestamp calculations
            timestamps_per_day = 1000
            current_day_progress = (state.timestamp % timestamps_per_day) / timestamps_per_day
            current_round = (state.timestamp // timestamps_per_day) + 1
            days_remaining = 7.0 - (current_round - 1) - current_day_progress
            TTE = max(days_remaining / 252.0, 1e-6)  # In years
            
            if S_t is not None and TTE > 1e-6:
                m_values = []
                v_values = []
                
                for symbol in voucher_symbols:
                    if symbol not in state.order_depths:
                        continue
                        
                    V_t = self.get_mid_price(symbol, state.order_depths[symbol])
                    K_str = symbol.split('_')[-1]
                    try:
                        K = int(K_str)
                    except ValueError:
                        continue
                        
                    if V_t is not None and V_t > 0:
                        try:
                            # Calculate moneyness
                            TTE_days = max(days_remaining, 1e-6)
                            m_t = math.log(K / S_t) / math.sqrt(TTE_days) if S_t > 0 and TTE_days > 0 else 0
                            
                            # Calculate IV
                            v_t = implied_volatility(V_t, S_t, K, TTE)
                            
                            if v_t > 1e-4:
                                m_values.append(m_t)
                                v_values.append(v_t)
                        except Exception:
                            continue
                            
                # Fit volatility curve if we have enough data points
                if len(m_values) >= 3:
                    try:
                        coeffs = np.polyfit(m_values, v_values, 2)
                        fitted_curve = np.poly1d(coeffs)
                        base_iv = fitted_curve(0)  # ATM IV
                        self.base_iv_history.append(base_iv)
                        trader_data['base_iv'] = base_iv
                    except Exception:
                        pass
        
        # Run individual strategies
        basket_component_trades = {}  # To track components for basket arbitrage
        
        for symbol, strategy in self.strategies.items():
            if symbol in state.order_depths:
                orders, strategy_conversions = strategy.run(state)
                
                # Add orders to result
                if orders:
                    result[symbol] = orders
                
                # Add conversions
                conversions += strategy_conversions
                
                # Handle basket components if this is a basket
                if symbol in ["PICNIC_BASKET1", "PICNIC_BASKET2"] and orders:
                    # Here we generate matching component orders
                    components = {
                        "PICNIC_BASKET1": {"CROISSANTS": 6, "JAMS": 3, "DJEMBES": 1},
                        "PICNIC_BASKET2": {"CROISSANTS": 4, "JAMS": 2}
                    }.get(symbol, {})
                    
                    # Calculate net basket position change from orders
                    net_basket_change = sum(order.quantity for order in orders)
                    
                    # Generate opposite orders for components
                    if net_basket_change != 0:
                        for component, ratio in components.items():
                            component_qty = -net_basket_change * ratio
                            
                            # Check position limits
                            current_position = state.position.get(component, 0)
                            limit = POSITION_LIMITS.get(component, 0)
                            
                            if component_qty > 0:  # Buying component
                                max_buy = limit - current_position
                                component_qty = min(component_qty, max_buy)
                            else:  # Selling component
                                max_sell = limit + current_position
                                component_qty = max(component_qty, -max_sell)
                            
                            if component_qty != 0:
                                if component not in basket_component_trades:
                                    basket_component_trades[component] = []
                                    
                                # Get mid-price for component
                                if component in state.order_depths:
                                    component_od = state.order_depths[component]
                                    if component_od.buy_orders and component_od.sell_orders:
                                        if component_qty > 0:  # Buying
                                            best_price = min(component_od.sell_orders.keys())
                                            basket_component_trades[component].append(
                                                Order(component, best_price, component_qty)
                                            )
                                        else:  # Selling
                                            best_price = max(component_od.buy_orders.keys())
                                            basket_component_trades[component].append(
                                                Order(component, best_price, component_qty)
                                            )
        
        # Add basket component trades to result
        for component, orders in basket_component_trades.items():
            if orders:
                if component not in result:
                    result[component] = []
                result[component].extend(orders)
        
        # Save strategy states
        strategy_state = {}
        for symbol, strategy in self.strategies.items():
            state_data = strategy.save()
            if state_data is not None:
                strategy_state[symbol] = state_data
        
        # Save trader data for next round
        trader_data['price_history'] = self.price_history
        trader_data['base_iv_history'] = self.base_iv_history
        trader_data['strategy_state'] = strategy_state
        
        serialized_trader_data = jsonpickle.encode(trader_data)
        
        logger.flush(state, result, conversions, trader_data)
        return result, conversions, serialized_trader_data
    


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
            [],#trader_data,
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