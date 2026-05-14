import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import pandas as pd, numpy as np
from rank_sizer import RankSizer

_root = os.path.join(os.path.dirname(__file__), '..', '..')
df = pd.read_parquet(os.path.join(_root, 'data/features/btc_features_full_probs.parquet'))
results = []

for base_threshold in [0.6, 0.7, 0.8, 0.9]:
    for lookback in [200, 500, 1000]:
        sizer = RankSizer(lookback=lookback, base_threshold=base_threshold, max_size=1.0)
        balance = 1.0; prev_pos = 0.0; prob_history = []
        for idx in range(60, len(df)-1):
            prob = df['catboost_prob'].iloc[idx]
            regime = df['hmm_state'].iloc[idx]
            vol = df['volatility'].iloc[idx]
            drawdown = max(0, 1 - balance)
            pos = sizer.size(prob, regime, vol, drawdown, prob_history)
            ret = df['log_return'].iloc[idx]
            fee = abs(pos - prev_pos) * 0.001
            balance *= np.exp(pos * ret - fee)
            prev_pos = pos
        trades = np.sum(np.diff(np.array(prob_history) != 0)) if len(prob_history) > 1 else 0
        results.append((base_threshold, lookback, balance, trades))
        print(f"Thresh {base_threshold}, Lookback {lookback}: Balance {balance:.4f}, Trades {trades}")

best = max(results, key=lambda x: x[2])
print(f"\nBest: Thresh {best[0]}, Lookback {best[1]}, Balance {best[2]:.4f}, Trades {best[3]}")