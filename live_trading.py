import asyncio, sqlite3, sys, os, pickle, numpy as np, pandas as pd, pandas_ta as ta
from datetime import datetime, timedelta, timezone
import ccxt  # synchronous, but used inside threads
from hmmlearn import hmm
from catboost import CatBoostClassifier
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src', 'backtesting'))
from rank_sizer import RankSizer
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src', 'sentiment'))
from sentiment_finbert import FinBERTSentiment
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src', 'utils'))
from rss_fetcher import fetch_crypto_news

# ── Config ─────────────────────────────────────
SYMBOL = 'BTC/USDT'
TIMEFRAME = '15m'
DB_PATH = 'data/trade_journal.db'
MAX_POS = 1.0
PAPER_TRADING = True
FETCH_TIMEOUT = 30   # seconds per network call

SIZER = RankSizer(lookback=1000, base_threshold=0.9, max_size=MAX_POS)
sentiment_model = FinBERTSentiment()

# Models (loaded once)
with open('models/catboost_signal.pkl', 'rb') as f:
    cat_model = pickle.load(f)
with open('models/feature_list.txt', 'r') as f:
    FEATURE_COLS = [line.strip() for line in f if line.strip()]
with open('models/hmm.pkl', 'rb') as f:
    hmm_model = pickle.load(f)

# Exchange instance (synchronous, used in threads)
exchange = ccxt.binance({'enableRateLimit': True, 'options': {'defaultType': 'spot'}})

# ── Database ───────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute('CREATE TABLE IF NOT EXISTS trades (ts TEXT, side TEXT, size REAL, price REAL, balance REAL)')
    conn.execute('CREATE TABLE IF NOT EXISTS signals (ts TEXT PRIMARY KEY, prob REAL, sentiment REAL, regime INT, target_pos REAL, actual_pos REAL)')
    return conn

# ── Feature builder ────────────────────────────
def compute_features(ohlcv, order_book, trades_df, sentiment_score):
    df = ohlcv.copy()
    df['rsi'] = ta.rsi(df['close'], length=14)
    df['volatility'] = df['close'].rolling(20).std()
    df['vol_z'] = (df['volatility'] - df['volatility'].rolling(300).mean()) / df['volatility'].rolling(300).std()
    adx = ta.adx(df['high'], df['low'], df['close'], length=14)
    df['adx'] = adx['ADX_14']
    df['dmp'] = adx['DMP_14']
    df['dmn'] = adx['DMN_14']
    df['vol_shock'] = df['volume'] / df['volume'].rolling(50).mean()
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    df['vol_10'] = df['log_return'].rolling(10).std()
    df['vol_30'] = df['log_return'].rolling(30).std()
    df['vol_ratio'] = df['vol_10'] / df['vol_30']

    if not trades_df.empty:
        cvd = (trades_df['taker_buy_vol'] - trades_df['taker_sell_vol']).resample('15min').sum()
        df['cvd'] = cvd.reindex(df.index, fill_value=0).values
    else:
        df['cvd'] = 0.0
    df['cvd_ma5'] = df['cvd'].rolling(5).mean()

    if order_book:
        imb = (order_book['bid_vol'] - order_book['ask_vol']) / (order_book['bid_vol'] + order_book['ask_vol'])
    else:
        imb = 0.0
    df['orderbook_imbalance'] = imb
    df['news_sentiment'] = sentiment_score

    hmm_features = df[['adx', 'volatility', 'vol_ratio', 'vol_shock']].tail(1).fillna(0)
    try:
        state = hmm_model.predict(hmm_features)[0]
        probs = hmm_model.predict_proba(hmm_features)[0]
    except:
        state = 0; probs = np.zeros(3)
    df['hmm_state'] = state
    for i in range(3): df[f'hmm_prob_{i}'] = probs[i]

    last = df.iloc[-1:][FEATURE_COLS].fillna(0)
    return last

# ── Blocking fetches (will be called in threads) ──
def fetch_all_data():
    """Returns (ohlcv_df, orderbook_dict, trades_agg_df)."""
    # OHLCV
    ohlcv_raw = exchange.fetch_ohlcv(SYMBOL, TIMEFRAME, limit=300)
    df = pd.DataFrame(ohlcv_raw, columns=['timestamp','open','high','low','close','volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)

    # Order book
    ob = exchange.fetch_order_book(SYMBOL, limit=20)
    order_book_data = {
        'bid_vol': sum(q for _, q in ob['bids']),
        'ask_vol': sum(q for _, q in ob['asks'])
    } if ob else None

    # Trades
    since = exchange.parse8601((datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat())
    raw_trades = exchange.fetch_trades(SYMBOL, since=since)
    trades_df = pd.DataFrame(raw_trades, columns=['timestamp','datetime','symbol','side','price','amount'])
    if not trades_df.empty:
        trades_df['timestamp'] = pd.to_datetime(trades_df['timestamp'], unit='ms')
        taker_buy = trades_df[trades_df['side']=='buy'].groupby(pd.Grouper(key='timestamp', freq='15min')).amount.sum()
        taker_sell = trades_df[trades_df['side']=='sell'].groupby(pd.Grouper(key='timestamp', freq='15min')).amount.sum()
        trades_agg = pd.DataFrame({'taker_buy_vol': taker_buy, 'taker_sell_vol': taker_sell}).fillna(0)
    else:
        trades_agg = pd.DataFrame(columns=['taker_buy_vol', 'taker_sell_vol'])
    return df, order_book_data, trades_agg

# ── Main async loop ─────────────────────────────
async def live_loop():
    conn = init_db()
    balance = 1.0
    current_pos = 0.0
    prob_history = []

    while True:
        try:
            # 1. Fetch all market data with timeout
            print("[>] Fetching data…")
            df, order_book_data, trades_agg = await asyncio.wait_for(
                asyncio.to_thread(fetch_all_data), timeout=FETCH_TIMEOUT
            )
            print(f"   Got {len(df)} OHLCV bars, last close {df['close'].iloc[-1]:.2f}")

            # 2. News sentiment (also with timeout)
            news_text = await asyncio.wait_for(
                asyncio.to_thread(fetch_crypto_news, hours_back=6, max_articles=10),
                timeout=20
            )
            sentiment = sentiment_model.score(news_text) if news_text else 0.0

            # 3. Features & prediction
            features = await asyncio.to_thread(compute_features, df, order_book_data, trades_agg, sentiment)
            prob = float(cat_model.predict_proba(features)[0, 1])
            if np.isnan(prob): prob = 0.0
            print(f"   CatBoost prob: {prob:.3f}, Sentiment: {sentiment:.2f}")

            # 4. Regime, vol, drawdown
            regime = features['hmm_state'].iloc[0] if 'hmm_state' in features else 0
            vol = df['close'].pct_change().rolling(20).std().iloc[-1]
            if np.isnan(vol): vol = 0.02
            dd = max(0.0, 1.0 - balance)

            # 5. Position size
            target_pos = SIZER.size(prob, regime, vol, dd, prob_history)

            # 6. Log signal
            ts_now = datetime.now(timezone.utc).isoformat()
            conn.execute('INSERT OR REPLACE INTO signals VALUES (?,?,?,?,?,?)',
                         (ts_now, prob, sentiment, regime, target_pos, current_pos))
            conn.commit()

            # 7. Simulate trade
            if abs(target_pos - current_pos) > 0.01:
                trade_size = target_pos - current_pos
                balance *= (1 - abs(trade_size) * 0.001)
                current_pos = target_pos
                side = 'BUY' if trade_size > 0 else 'SELL'
                print(f"[{ts_now}] TRADE: {side} {abs(trade_size):.3f} | Balance {balance:.4f}")
                conn.execute('INSERT INTO trades VALUES (?,?,?,?,?)',
                             (ts_now, side, abs(trade_size), df['close'].iloc[-1], balance))
                conn.commit()

            # 8. Update P&L
            if current_pos > 0:
                ret = df['close'].pct_change().iloc[-1]
                if not np.isnan(ret):
                    balance *= (1 + current_pos * ret)

            # 9. Sleep until next bar
            now = datetime.now(timezone.utc)
            sec = (now.minute * 60 + now.second) % 900
            sleep_time = 900 - sec + 2
            print(f"💤 Next bar in {sleep_time:.0f}s\n")
            await asyncio.sleep(sleep_time)

        except asyncio.TimeoutError:
            print("❌ Network timeout – retrying in 30s")
            await asyncio.sleep(30)
        except Exception as e:
            print(f"❌ Loop error: {e}")
            await asyncio.sleep(30)

if __name__ == '__main__':
    asyncio.run(live_loop())