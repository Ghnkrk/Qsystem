import pandas as pd, numpy as np, pickle, os
import pandas_ta as ta

_root = os.path.join(os.path.dirname(__file__), '..', '..')

# Load raw
df = pd.read_parquet(os.path.join(_root, 'data/raw/btc_ohlcv_BTC_USDT_15m.parquet'))
df.columns = ['open','high','low','close','volume']
trades = pd.read_parquet(os.path.join(_root, 'data/raw/btc_trades_BTC_USDT_15m.parquet'))
trades.index = pd.to_datetime(trades.index)
df.index = pd.to_datetime(df.index)

# Technicals
df['rsi'] = ta.rsi(df['close'], length=14)
df['volatility'] = df['close'].rolling(20).std()
df['vol_z'] = (df['volatility'] - df['volatility'].rolling(300).mean()) / df['volatility'].rolling(300).std()
adx = ta.adx(df['high'], df['low'], df['close'], length=14)
df['adx'] = adx['ADX_14']
df['dmp'] = adx['DMP_14']
df['dmn'] = adx['DMN_14']
df['vol_shock'] = df['volume'] / df['volume'].rolling(50).mean()
# Microstructure CVD
cvd = (trades['taker_buy_vol'] - trades['taker_sell_vol']).resample('15min').sum()
df['cvd'] = cvd.reindex(df.index, fill_value=0)
df['cvd_ma5'] = df['cvd'].rolling(5).mean()
# Vol cone
df['log_return'] = np.log(df['close'] / df['close'].shift(1))
df['vol_10'] = df['log_return'].rolling(10).std()
df['vol_30'] = df['log_return'].rolling(30).std()
df['vol_ratio'] = df['vol_10'] / df['vol_30']

# HMM
with open(os.path.join(_root, 'models/hmm.pkl'), 'rb') as f:
    hmm_model = pickle.load(f)
feat = df[['adx','volatility','vol_ratio','vol_shock']].fillna(0)
feat_std = (feat - feat.mean()) / feat.std()
probas = hmm_model.predict_proba(feat_std)
for i in range(3):
    df[f'hmm_prob_{i}'] = probas[:, i]
df['hmm_state'] = hmm_model.predict(feat_std)

# TARGET — 8 bars forward, 1.5% gross → ~1.4% net after fee
df['fwd_8_return'] = df['close'].shift(-8) / df['close'] - 1
df['target'] = (df['fwd_8_return'] > 0.015).astype(int)

df.dropna(inplace=True)
df.to_parquet(os.path.join(_root, 'data/features/btc_features_full.parquet'))
print(f"Shape: {df.shape}, Target ratio: {df['target'].mean():.3f}")