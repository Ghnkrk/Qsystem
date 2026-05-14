import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import pandas as pd
import numpy as np
from kelly_sizer import KellySizer

_root = os.path.join(os.path.dirname(__file__), '..', '..')
df = pd.read_parquet(os.path.join(_root, 'data/features/btc_features_full_probs.parquet'))
sizer = KellySizer(max_size=1.0, kelly_fraction=0.25)

balance = 1.0
prev_pos = 0.0
positions = []
for idx in range(60, len(df)-1):
    prob = df['catboost_prob'].iloc[idx]
    regime = df['hmm_state'].iloc[idx]
    vol = df['volatility'].iloc[idx]
    drawdown = max(0, 1 - balance)
    pos = sizer.size(prob, regime, vol, drawdown)
    positions.append(pos)
    ret = df['log_return'].iloc[idx]
    fee = abs(pos - prev_pos) * 0.001
    balance *= np.exp(pos * ret - fee)
    prev_pos = pos

print(f"Final balance: {balance:.4f}")
print(f"Avg position: {np.mean(positions):.3f}, Max: {np.max(positions):.3f}, Trades: {np.sum(np.diff(positions) != 0)}")