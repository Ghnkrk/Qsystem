import ccxt, pandas as pd, time, os
from datetime import datetime, timedelta

_root = os.path.join(os.path.dirname(__file__), '..', '..')

SYMBOL = 'BTC/USDT'
TIMEFRAME = '15m'
DAYS_BACK = 60
exchange = ccxt.binance({'enableRateLimit': True, 'options': {'defaultType': 'spot'}})

def retry(func, *args, **kwargs):
    for i in range(5):
        try: return func(*args, **kwargs)
        except Exception as e:
            print(f"Retry {i+1}: {e}"); time.sleep(10)
    return None

def fetch_ohlcv_since(since):
    all_candles = []
    while since < exchange.milliseconds():
        candles = retry(exchange.fetch_ohlcv, SYMBOL, TIMEFRAME, since=since, limit=1000)
        if not candles: break
        since = candles[-1][0] + 60000
        all_candles += candles
    return all_candles

def fetch_orderbook_snapshots(limit=20):
    ob = retry(exchange.fetch_order_book, SYMBOL, limit)
    if not ob: return None
    bids = sum([q for _, q in ob['bids'][:limit]])
    asks = sum([q for _, q in ob['asks'][:limit]])
    return {'bid_vol': bids, 'ask_vol': asks, 'imbalance': (bids - asks)/(bids+asks) if (bids+asks)>0 else 0}

def fetch_trades_since(since):
    raw = retry(exchange.fetch_trades, SYMBOL, since=since)
    if not raw: return None
    df = pd.DataFrame(raw, columns=['timestamp','datetime','symbol','side','price','amount'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)
    taker_buy = df[df['side']=='buy']['amount'].resample('15min').sum()
    taker_sell = df[df['side']=='sell']['amount'].resample('15min').sum()
    return pd.DataFrame({'taker_buy_vol': taker_buy, 'taker_sell_vol': taker_sell}).fillna(0)

# ---- main ----
since = exchange.parse8601((datetime.utcnow() - timedelta(days=DAYS_BACK)).isoformat())
candles = fetch_ohlcv_since(since)
df_ohlcv = pd.DataFrame(candles, columns=['ts','o','h','l','c','v'])
df_ohlcv['ts'] = pd.to_datetime(df_ohlcv['ts'], unit='ms')
df_ohlcv.set_index('ts', inplace=True)
df_ohlcv.to_parquet(os.path.join(_root, 'data/raw/btc_ohlcv_BTC_USDT_15m.parquet'))

# Save order book snapshot (we'll use one snapshot per bar later; for now just test)
ob = fetch_orderbook_snapshots()
print("Orderbook snapshot:", ob)

# Save trades aggregated (use latest bar's timestamp as approximation; better: continuous collection)
trades_df = fetch_trades_since(exchange.parse8601((datetime.utcnow() - timedelta(hours=2)).isoformat()))
if trades_df is not None:
    trades_df.to_parquet(os.path.join(_root, 'data/raw/btc_trades_BTC_USDT_15m.parquet'))