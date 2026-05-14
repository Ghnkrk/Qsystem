import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'sentiment'))
import pandas as pd, numpy as np
from rank_sizer import RankSizer
from sentiment_finbert import FinBERTSentiment  # the class from Step 5d

_root = os.path.join(os.path.dirname(__file__), '..', '..')
df = pd.read_parquet(os.path.join(_root, 'data/features/btc_features_full_probs.parquet'))
sizer = RankSizer(lookback=500, base_threshold=0.6, max_size=1.0)

# We don’t have live news for historical bars, but we can simulate
# the FinBERT sentiment from the news_labeled.csv aggregated to 15-min.
# Quick & dirty: load the news_sentiment already in the feature set
# (from step 5e), and use it as a proxy gate.
# If that column exists, use it; else skip.
if 'news_sentiment' in df.columns:
    sentiment_gate = df['news_sentiment'].values
else:
    print("news_sentiment column not found. Run build_sentiment_feature.py first.")
    exit()

balance = 1.0; prev_pos = 0.0
positions = []; prob_history = []

for idx in range(60, len(df)-1):
    prob = df['catboost_prob'].iloc[idx]
    regime = df['hmm_state'].iloc[idx]
    vol = df['volatility'].iloc[idx]
    drawdown = max(0, 1 - balance)
    sent = sentiment_gate[idx]
    
    # Only allow long if sentiment is positive (bullish)
    if sent <= 0:
        pos = 0.0
    else:
        pos = sizer.size(prob, regime, vol, drawdown, prob_history)
    positions.append(pos)
    
    ret = df['log_return'].iloc[idx]
    fee = abs(pos - prev_pos) * 0.001
    balance *= np.exp(pos * ret - fee)
    prev_pos = pos

print(f"Final balance (with sentiment gate): {balance:.4f}")
print(f"Avg position: {np.mean(positions):.3f}, Trades: {np.sum(np.diff(positions) != 0)}")