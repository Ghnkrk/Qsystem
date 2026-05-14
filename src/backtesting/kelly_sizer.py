import numpy as np

class KellySizer:
    """
    Dynamic position sizing using fractional Kelly criterion.
    
    f = (p * b - q) / b   (Kelly fraction)
    where:
      p = signal probability of a win (catboost_prob)
      q = 1 - p
      b = win/loss ratio (estimated or fixed, e.g. 1.0)
    
    We then scale f by a regime factor (trending = high, choppy = low)
    and a volatility factor (low vol = larger, high vol = smaller).
    """
    def __init__(self, max_size=1.0, kelly_fraction=0.25, win_loss_ratio=1.0):
        self.max_size = max_size
        self.kelly_fraction = kelly_fraction  # fractional Kelly
        self.b = win_loss_ratio               # net odds

    def size(self, signal_prob, regime, volatility, drawdown):
        # Basic Kelly fraction
        p = np.clip(signal_prob, 0.01, 0.99)
        q = 1 - p
        kelly = (p * self.b - q) / self.b
        kelly = max(0.0, kelly)  # only bet if positive edge

        # Regime adjustment: state 0,1,2 (assume 1 is trending)
        # Boost when trending, reduce when choppy
        if regime == 1:
            kelly *= 1.2
        elif regime == 2:
            kelly *= 0.5

        # Volatility adjustment: lower when vol is high
        vol_norm = volatility / 0.015  # normalize to ~1 at typical vol
        kelly *= (1 / (vol_norm + 0.5))  # soft damp

        # Drawdown protection: linear reduction if drawdown > 10%
        if drawdown > 0.1:
            kelly *= max(0.1, 1 - drawdown)

        kelly *= self.kelly_fraction
        return min(kelly, self.max_size)