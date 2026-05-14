import pickle, pandas as pd, numpy as np, ccxt, pandas_ta as ta, sys, os
from datetime import datetime, timedelta

_root = os.path.join(os.path.dirname(__file__), '..', '..')

# Load model and feature list
with open(os.path.join(_root, 'models/catboost_signal.pkl'),'rb') as f:
    model = pickle.load(f)
with open(os.path.join(_root, 'models/feature_list.txt'),'r') as f:
    feature_cols = f.read().splitlines()
# Ensure hmm_state is in feature list (should be)
cat_feat_idx = [feature_cols.index('hmm_state')] if 'hmm_state' in feature_cols else []

# Load HMM
with open(os.path.join(_root, 'models/hmm.pkl'),'rb') as f:
    hmm = pickle.load(f)

# Fetch current data (last 500 bars for rolling indicators)
exchange = ccxt.binance({'enableRateLimit': True, 'options': {'defaultType': 'spot'}})
since = exchange.parse8601((datetime.utcnow() - timedelta(hours=200)).isoformat())
candles = exchange.fetch_ohlcv('BTC/USDT', '15m', since=since, limit=1000)
df = pd.DataFrame(candles, columns=['ts','open','high','low','close','volume'])
df['ts'] = pd.to_datetime(df['ts'], unit='ms')
df.set_index('ts', inplace=True)

# Compute features (same as features.py)
df['rsi'] = ta.rsi(df['close'], length=14)
df['volatility'] = df['close'].rolling(20).std()
df['vol_z'] = (df['volatility'] - df['volatility'].rolling(300).mean()) / df['volatility'].rolling(300).std()
adx = ta.adx(df['high'], df['low'], df['close'], length=14)
df['adx'] = adx['ADX_14']
df['dmp'] = adx['DMP_14']
df['dmn'] = adx['DMN_14']
df['vol_shock'] = df['volume'] / df['volume'].rolling(50).mean()
# CVD approximation: use 0 (no historical trades here)
df['cvd'] = 0; df['cvd_ma5'] = 0
# Vol cone
df['log_return'] = np.log(df['close'] / df['close'].shift(1))
df['vol_10'] = df['log_return'].rolling(10).std()
df['vol_30'] = df['log_return'].rolling(30).std()
df['vol_ratio'] = df['vol_10'] / df['vol_30']

# HMM probs
feat = df[['adx','volatility','vol_ratio','vol_shock']].fillna(0)
if len(feat.dropna()) > 0:
    feat_std = (feat - feat.mean()) / feat.std()
    probas = hmm.predict_proba(feat_std)
    for i in range(3):
        df[f'hmm_prob_{i}'] = probas[:, i]
    df['hmm_state'] = hmm.predict(feat_std)
else:
    for i in range(3):
        df[f'hmm_prob_{i}'] = np.nan
    df['hmm_state'] = np.nan

df.dropna(inplace=True)
last_row = df.iloc[-1:][feature_cols].copy()
# Ensure hmm_state is categorical (if needed)
if 'hmm_state' in last_row.columns:
    last_row['hmm_state'] = last_row['hmm_state'].astype(int)

prob = model.predict_proba(last_row)[0,1]
print(f"Live CatBoost probability of +1.5% move in next 2h: {prob:.4f}")