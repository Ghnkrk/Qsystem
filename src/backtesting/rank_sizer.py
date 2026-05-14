import numpy as np

class RankSizer:
    """
    Maps signal rank (percentile within rolling window) to position size.
    Automatically adapts to any signal distribution.
    """
    def __init__(self, lookback=500, base_threshold=0.6, max_size=1.0):
        self.lookback = lookback
        self.base_threshold = base_threshold
        self.max_size = max_size

    def size(self, prob, regime, volatility, drawdown, prob_history):
        # Add current prob to history (skip NaN)
        if not np.isnan(prob):
            prob_history.append(prob)
        if len(prob_history) < 50:
            return 0.0  # not enough data
        
        # Keep only recent lookback
        recent = prob_history[-self.lookback:]
        
        # Compute rank percentile of current prob
        rank = (np.sum(recent < prob) + 0.5 * np.sum(recent == prob)) / len(recent)
        rank = np.clip(rank, 0, 1)
        
        # Only trade if rank exceeds base threshold
        if rank < self.base_threshold:
            return 0.0
        
        # Base size: scale rank above threshold
        base = (rank - self.base_threshold) / (1.0 - self.base_threshold) * self.max_size

        # Regime adjustment: state 1 = trending (highest)
        if regime == 1:
            base *= 1.0
        elif regime == 2:
            base *= 0.5
        else:
            base *= 0.7

        # Volatility damping
        vol_norm = np.clip(volatility / 0.015, 0.5, 3)
        base /= vol_norm

        # Drawdown protection
        if drawdown > 0.2:
            return 0.0
        elif drawdown > 0.1:
            base *= (1.0 - (drawdown - 0.1) * 10)

        return min(base, self.max_size)