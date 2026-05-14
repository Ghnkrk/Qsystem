import pandas as pd, numpy as np, os
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import TimeSeriesSplit
import optuna
import pickle

_root = os.path.join(os.path.dirname(__file__), '..', '..')

# ── Load features ──────────────────────────────
df = pd.read_parquet(os.path.join(_root, 'data/features/btc_features_full.parquet'))
feature_cols = [c for c in df.columns if c not in ['target','fwd_8_return','log_return','close','open','high','low']]
X = df[feature_cols]
y = df['target']
scale_pos_weight = (len(y) - y.sum()) / y.sum()   # approx 49 based on 2% positive

# ── Walk-forward cross-validation ───────────────
tscv = TimeSeriesSplit(n_splits=5)
# We'll store per-fold AUC for Optuna objective
def objective(trial):
    params = {
        'iterations': trial.suggest_int('iterations', 200, 800),
        'depth': trial.suggest_int('depth', 4, 8),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 10),
        'random_strength': trial.suggest_float('random_strength', 1e-2, 5),
        'border_count': 64,
        'verbose': False,
        'task_type': 'CPU',
        'loss_function': 'Logloss',
        'eval_metric': 'AUC',
        'early_stopping_rounds': 50,
        'scale_pos_weight': scale_pos_weight
    }
    aucs = []

    for train_idx, val_idx in tscv.split(X):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
        model = CatBoostClassifier(**params)
        model.fit(X_tr, y_tr, eval_set=(X_val, y_val),cat_features=['hmm_state'], verbose=False)
        # Predict on val
        preds = model.predict_proba(X_val)[:,1]
        # Simple AUC
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y_val, preds)
        aucs.append(auc)
    return np.mean(aucs)

# ── Optuna study ─────────────────────────────────
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=30, show_progress_bar=True)

# ── Fit final model on all data with best params ─
best_params = study.best_params
best_params['iterations'] = 500  # fixed for final
best_params['early_stopping_rounds'] = 50
best_params['eval_metric'] = 'AUC'
best_params['loss_function'] = 'Logloss'
best_params['verbose'] = False
final_model = CatBoostClassifier(**best_params)
final_model.fit(X, y,cat_features=['hmm_state'], verbose=False)

# Save model and feature list
with open(os.path.join(_root, 'models/catboost_signal.pkl'), 'wb') as f:
    pickle.dump(final_model, f)
feature_list = open(os.path.join(_root, 'models/feature_list.txt'), 'w')
for feat in feature_cols:
    feature_list.write(feat+'\n')
feature_list.close()
print(f"Best AUC: {study.best_value:.3f}")
print("Model saved.")