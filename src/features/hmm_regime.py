import pandas as pd, numpy as np, os
from hmmlearn import hmm
import pickle

_root = os.path.join(os.path.dirname(__file__), '..', '..')

df = pd.read_parquet(os.path.join(_root, 'data/features/btc_features_v2.parquet'))
# Use volatility and trend proxies
features = df[['adx', 'volatility', 'vol_ratio', 'vol_shock']].copy()
features = (features - features.mean()) / features.std()  # standardise

# Train HMM with 3 hidden states
model = hmm.GaussianHMM(n_components=3, covariance_type="full", n_iter=1000, random_state=42)
model.fit(features)

# Predict states and probabilities
states = model.predict(features)
probas = model.predict_proba(features)  # (N, 3)

# Append to feature DataFrame
for i in range(3):
    df[f'hmm_prob_{i}'] = probas[:, i]
df['hmm_state'] = states

# Save augmented features
df.to_parquet(os.path.join(_root, 'data/features/btc_features_hmm.parquet'))
with open(os.path.join(_root, 'models/hmm.pkl'), 'wb') as f:
    pickle.dump(model, f)
print(f"Regime states added. State distribution: {np.unique(states, return_counts=True)}")