import pandas as pd, numpy as np, pickle, os
from catboost import CatBoostClassifier

_root = os.path.join(os.path.dirname(__file__), '..', '..')

# Load full feature set
df = pd.read_parquet(os.path.join(_root, 'data/features/btc_features_full.parquet'))
with open(os.path.join(_root, 'models/feature_list.txt'),'r') as f:
    feature_cols = [line.strip() for line in f if line.strip()]

X = df[feature_cols].values
y = df['target'].values

# Params from the saved final model (or we can use the best Optuna params we stored)
# For simplicity, use the same base CatBoost params as in model_train.py's final model
params = {
    'iterations': 500,
    'depth': 7,       # typical best from Optuna search, adjust if you stored them
    'learning_rate': 0.03,
    'l2_leaf_reg': 2.5,
    'random_strength': 2.5,
    'border_count': 64,
    'loss_function': 'Logloss',
    'eval_metric': 'AUC',
    'task_type': 'CPU',
    'verbose': False,
}

min_train = 1000       # smallest initial training window
retrain_every = 200    # retrain frequency

probs = np.full(len(df), np.nan)

# Walk forward
for start_idx in range(min_train, len(df)):
    # Retrain only periodically
    if start_idx == min_train or (start_idx - min_train) % retrain_every == 0:
        print(f"Retraining at bar {start_idx}/{len(df)}")
        X_train = X[:start_idx]
        y_train = y[:start_idx]
        model = CatBoostClassifier(**params)
        model.fit(X_train, y_train, verbose=False)
    # Predict next bar
    probs[start_idx] = model.predict_proba(X[start_idx].reshape(1, -1))[0, 1]

# Save
df['catboost_prob'] = probs
df.to_parquet(os.path.join(_root, 'data/features/btc_features_full_probs.parquet'))
print("✅ Out-of-sample catboost_prob added.")