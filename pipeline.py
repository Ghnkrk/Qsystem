"""
pipeline.py -- Full Qsystem1.1 Pipeline
========================================
Stages:
  1. Data Ingestion      -- fetch raw OHLCV + trades from Binance
  2. Technical Features  -- RSI, ADX, vol-cone, CVD -> btc_features_v2.parquet
  3. HMM Regime          -- fit GaussianHMM(3 states), append hmm_state/probs
  4. Sentiment (FinBERT) -- score news_labeled.csv, merge to 15-min bars
  5. Model Training      -- Optuna-tuned CatBoost (walk-forward CV)
  6. OOS Probabilities   -- rolling walk-forward predict -> catboost_prob column
  7. Backtest            -- Kelly-sized event-driven backtest + full metrics

Usage:
  uv run pipeline.py                 # full pipeline from scratch
  uv run pipeline.py --from-stage 4  # start at sentiment (skip ingestion/HMM)
  uv run pipeline.py --backtest-only # only stage 7 (data already on disk)
  uv run pipeline.py --no-train      # skip Optuna; use saved model -> OOS + backtest

Flags:
  --from-stage N    start from stage N (1-7)
  --backtest-only   alias for --from-stage 7
  --no-train        skip training, go straight to OOS probs + backtest
"""

import os, sys, argparse, time, pickle, warnings
import numpy as np
import pandas as pd
import pandas_ta as ta

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RAW_OHLCV   = "data/raw/btc_ohlcv_BTC_USDT_15m.parquet"
RAW_TRADES  = "data/raw/btc_trades_BTC_USDT_15m.parquet"
FEAT_V2     = "data/features/btc_features_v2.parquet"
FEAT_HMM    = "data/features/btc_features_hmm.parquet"
FEAT_FULL   = "data/features/btc_features_full.parquet"
FEAT_PROBS  = "data/features/btc_features_full_probs.parquet"
HMM_PKL     = "models/hmm.pkl"
MODEL_PKL   = "models/catboost_signal.pkl"
FEAT_LIST   = "models/feature_list.txt"
NEWS_CSV    = "data/news_labeled.csv"

os.makedirs("data/raw",      exist_ok=True)
os.makedirs("data/features", exist_ok=True)
os.makedirs("models",        exist_ok=True)
os.makedirs("logs",          exist_ok=True)

# ---------------------------------------------------------------------------
# CLI args
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Qsystem1.1 full pipeline")
parser.add_argument("--from-stage",    type=int, default=1,
                    help="Start from stage N (1-7)")
parser.add_argument("--backtest-only", action="store_true",
                    help="Only run backtest (stage 7)")
parser.add_argument("--no-train",      action="store_true",
                    help="Skip Optuna training; load existing model")
args = parser.parse_args()

start_stage = 7 if args.backtest_only else args.from_stage
if args.no_train and start_stage < 6:
    start_stage = 6   # skip to OOS probs


def banner(stage: int, title: str):
    print()
    print("=" * 70)
    print(f"  STAGE {stage}: {title}")
    print("=" * 70)
    print()


# ===========================================================================
# STAGE 1 -- Data Ingestion
# ===========================================================================
if start_stage <= 1:
    banner(1, "Data Ingestion  (Binance OHLCV + Trades)")
    import ccxt
    from datetime import datetime, timedelta

    SYMBOL    = "BTC/USDT"
    TIMEFRAME = "15m"
    DAYS_BACK = 60

    exchange = ccxt.binance({"enableRateLimit": True, "options": {"defaultType": "spot"}})

    def _retry(func, *a, **kw):
        for i in range(5):
            try:
                return func(*a, **kw)
            except Exception as e:
                print(f"  Retry {i+1}: {e}")
                time.sleep(10)
        return None

    since = exchange.parse8601((datetime.utcnow() - timedelta(days=DAYS_BACK)).isoformat())
    all_candles = []
    while since < exchange.milliseconds():
        candles = _retry(exchange.fetch_ohlcv, SYMBOL, TIMEFRAME, since=since, limit=1000)
        if not candles:
            break
        since = candles[-1][0] + 60_000
        all_candles += candles

    df_ohlcv = pd.DataFrame(all_candles, columns=["ts", "o", "h", "l", "c", "v"])
    df_ohlcv["ts"] = pd.to_datetime(df_ohlcv["ts"], unit="ms")
    df_ohlcv.set_index("ts", inplace=True)
    df_ohlcv.to_parquet(RAW_OHLCV)
    print(f"  [OK] OHLCV saved -- {len(df_ohlcv):,} bars")

    # Recent trades (last 2 h) for CVD seed
    trades_since = exchange.parse8601((datetime.utcnow() - timedelta(hours=2)).isoformat())
    raw_trades = _retry(exchange.fetch_trades, SYMBOL, since=trades_since)
    if raw_trades:
        df_tr = pd.DataFrame(raw_trades,
                             columns=["timestamp", "datetime", "symbol", "side", "price", "amount"])
        df_tr["timestamp"] = pd.to_datetime(df_tr["timestamp"], unit="ms")
        df_tr.set_index("timestamp", inplace=True)
        taker_buy  = df_tr[df_tr["side"] == "buy" ]["amount"].resample("15min").sum()
        taker_sell = df_tr[df_tr["side"] == "sell"]["amount"].resample("15min").sum()
        trades_agg = pd.DataFrame({"taker_buy_vol": taker_buy,
                                   "taker_sell_vol": taker_sell}).fillna(0)
        trades_agg.to_parquet(RAW_TRADES)
        print(f"  [OK] Trades saved -- {len(trades_agg)} bars")
    else:
        pd.DataFrame({"taker_buy_vol": [], "taker_sell_vol": []}).to_parquet(RAW_TRADES)
        print("  [WARN] No trades fetched -- placeholder written")


# ===========================================================================
# STAGE 2 -- Technical Feature Engineering (v2 base)
# ===========================================================================
if start_stage <= 2:
    banner(2, "Technical Feature Engineering (base / v2)")

    df = pd.read_parquet(RAW_OHLCV)
    df.columns = ["open", "high", "low", "close", "volume"]
    df.index   = pd.to_datetime(df.index)

    trades = pd.read_parquet(RAW_TRADES)
    trades.index = pd.to_datetime(trades.index)

    df["rsi"]        = ta.rsi(df["close"], length=14)
    df["volatility"] = df["close"].rolling(20).std()
    df["vol_z"]      = ((df["volatility"] - df["volatility"].rolling(300).mean())
                        / df["volatility"].rolling(300).std())

    adx_df     = ta.adx(df["high"], df["low"], df["close"], length=14)
    df["adx"]  = adx_df["ADX_14"]
    df["dmp"]  = adx_df["DMP_14"]
    df["dmn"]  = adx_df["DMN_14"]

    df["vol_shock"]  = df["volume"] / df["volume"].rolling(50).mean()
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    df["vol_10"]     = df["log_return"].rolling(10).std()
    df["vol_30"]     = df["log_return"].rolling(30).std()
    df["vol_ratio"]  = df["vol_10"] / df["vol_30"]

    # CVD
    cvd = (trades["taker_buy_vol"] - trades["taker_sell_vol"]).resample("15min").sum()
    df["cvd"]     = cvd.reindex(df.index, fill_value=0)
    df["cvd_ma5"] = df["cvd"].rolling(5).mean()

    df["fwd_1_return"] = df["close"].shift(-1) / df["close"] - 1
    df["fwd_8_return"] = df["close"].shift(-8) / df["close"] - 1
    df["target"]       = (df["fwd_8_return"] > 0.015).astype(int)

    df.dropna(subset=["adx", "volatility", "vol_ratio", "vol_shock"], inplace=True)
    df.to_parquet(FEAT_V2)
    print(f"  [OK] v2 features saved -- shape {df.shape}, "
          f"target ratio {df['target'].mean():.3f}")


# ===========================================================================
# STAGE 3 -- HMM Regime Detection
# ===========================================================================
if start_stage <= 3:
    banner(3, "HMM Regime Detection  (3-state GaussianHMM)")
    from hmmlearn import hmm as hmmlearn_hmm

    df = pd.read_parquet(FEAT_V2)
    hmm_feat = df[["adx", "volatility", "vol_ratio", "vol_shock"]].copy()
    hmm_feat = (hmm_feat - hmm_feat.expanding(min_periods=100).mean()) / hmm_feat.expanding(min_periods=100).std()
    hmm_feat = hmm_feat.fillna(0)

    model_hmm = hmmlearn_hmm.GaussianHMM(
        n_components=3, covariance_type="full", n_iter=1000, random_state=42
    )
    model_hmm.fit(hmm_feat)

    states = model_hmm.predict(hmm_feat)
    probas = model_hmm.predict_proba(hmm_feat)

    for i in range(3):
        df[f"hmm_prob_{i}"] = probas[:, i]
    df["hmm_state"] = states

    df.to_parquet(FEAT_HMM)
    with open(HMM_PKL, "wb") as fh:
        pickle.dump(model_hmm, fh)

    unique, counts = np.unique(states, return_counts=True)
    print(f"  [OK] HMM fitted -- state distribution: {dict(zip(unique.tolist(), counts.tolist()))}")


# ===========================================================================
# STAGE 4 -- Sentiment Scoring with FinBERT
# ===========================================================================
if start_stage <= 4:
    banner(4, "Sentiment Scoring  (ProsusAI/finbert)")
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from tqdm import tqdm

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    tok_fb   = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    mod_fb   = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").to(device)
    mod_fb.eval()

    # Detect label positions from model config (robust to label-order changes)
    id2label = mod_fb.config.id2label
    labels   = [id2label[i] for i in range(len(id2label))]
    idx_pos  = labels.index("positive")
    idx_neg  = labels.index("negative")
    print(f"  Label order: {labels}  pos_idx={idx_pos}  neg_idx={idx_neg}")

    news = pd.read_csv(NEWS_CSV, parse_dates=["datetime"])
    news = news.dropna(subset=["text"])
    news["text"] = news["text"].astype(str).str[:512]
    print(f"  Loaded {len(news):,} news articles")

    scores     = []
    batch_size = 32
    for i in tqdm(range(0, len(news), batch_size), desc="  FinBERT"):
        batch  = news.iloc[i : i + batch_size]
        inputs = tok_fb(
            list(batch["text"]),
            truncation=True, padding=True, max_length=128, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            probs = torch.softmax(mod_fb(**inputs).logits, dim=1).cpu().numpy()
        scores.extend((probs[:, idx_pos] - probs[:, idx_neg]).tolist())

    news["sentiment"] = scores

    # Aggregate to 15-min bars
    news["bar_ts"] = news["datetime"].dt.floor("15min")
    sentiment_bars = (
        news.groupby("bar_ts")["sentiment"].mean().reset_index()
            .rename(columns={"sentiment": "news_sentiment"})
    )

    # Merge with HMM features
    feat_hmm = pd.read_parquet(FEAT_HMM)
    feat_hmm.index      = pd.to_datetime(feat_hmm.index)
    feat_hmm["bar_ts"]  = feat_hmm.index.floor("15min")
    sentiment_bars["bar_ts"] = pd.to_datetime(sentiment_bars["bar_ts"])

    merged = feat_hmm.merge(sentiment_bars, on="bar_ts", how="left")
    merged.index = feat_hmm.index
    merged["news_sentiment"] = merged["news_sentiment"].fillna(0)
    merged.drop(columns=["bar_ts"], inplace=True)
    merged.to_parquet(FEAT_FULL)
    print(f"  [OK] Full feature set saved -- shape {merged.shape}")


# ===========================================================================
# STAGE 5 -- CatBoost Model Training (Optuna 30 trials)
# ===========================================================================
if start_stage <= 5 and not args.no_train:
    banner(5, "CatBoost Model Training  (Optuna, 30 trials)")
    from catboost import CatBoostClassifier
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import roc_auc_score
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    df_feat = pd.read_parquet(FEAT_FULL)
    EXCLUDE = {"target", "fwd_8_return", "fwd_1_return", "log_return", "close", "open", "high", "low"}
    feature_cols = [c for c in df_feat.columns if c not in EXCLUDE]
    X = df_feat[feature_cols]
    y = df_feat["target"]
    scale_pos_weight = (len(y) - y.sum()) / y.sum()
    tscv = TimeSeriesSplit(n_splits=5)
    cat_features_cb = ["hmm_state"] if "hmm_state" in feature_cols else []

    def objective(trial):
        params = {
            "iterations":            trial.suggest_int("iterations", 200, 800),
            "depth":                 trial.suggest_int("depth", 4, 8),
            "learning_rate":         trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "l2_leaf_reg":           trial.suggest_float("l2_leaf_reg", 1, 10),
            "random_strength":       trial.suggest_float("random_strength", 1e-2, 5),
            "border_count":          64,
            "verbose":               False,
            "task_type":             "CPU",
            "loss_function":         "Logloss",
            "eval_metric":           "AUC",
            "early_stopping_rounds": 50,
            "scale_pos_weight":      scale_pos_weight,
        }
        aucs = []
        for tr_idx, val_idx in tscv.split(X):
            X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
            m = CatBoostClassifier(**params)
            m.fit(X_tr, y_tr, eval_set=(X_val, y_val),
                  cat_features=cat_features_cb, verbose=False)
            aucs.append(roc_auc_score(y_val, m.predict_proba(X_val)[:, 1]))
        return np.mean(aucs)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=30, show_progress_bar=True)

    best_params = study.best_params
    best_params.update({
        "iterations":            500,
        "early_stopping_rounds": 50,
        "eval_metric":           "AUC",
        "loss_function":         "Logloss",
        "verbose":               False,
        "scale_pos_weight":      scale_pos_weight,
    })
    final_model = CatBoostClassifier(**best_params)
    final_model.fit(X, y, cat_features=cat_features_cb, verbose=False)

    with open(MODEL_PKL, "wb") as fh:
        pickle.dump(final_model, fh)
    with open(FEAT_LIST, "w") as fh:
        fh.write("\n".join(feature_cols))
    print(f"  [OK] Best CV AUC: {study.best_value:.4f}  |  Model saved to {MODEL_PKL}")


# ===========================================================================
# STAGE 6 -- OOS Probabilities (rolling walk-forward)
# ===========================================================================
if start_stage <= 6:
    banner(6, "OOS Probability Generation  (rolling walk-forward CatBoost)")
    from catboost import CatBoostClassifier

    df_feat = pd.read_parquet(FEAT_FULL)
    with open(FEAT_LIST, "r") as fh:
        feature_cols = [ln.strip() for ln in fh if ln.strip()]

    X_all = df_feat[feature_cols].values
    y_all = df_feat["target"].values

    params_oos = {
        "iterations":      500,
        "depth":           7,
        "learning_rate":   0.03,
        "l2_leaf_reg":     2.5,
        "random_strength": 2.5,
        "border_count":    64,
        "loss_function":   "Logloss",
        "eval_metric":     "AUC",
        "task_type":       "CPU",
        "verbose":         False,
    }

    min_train     = 1000
    retrain_every = 200
    probs_oos     = np.full(len(df_feat), np.nan)
    oos_model     = None

    for idx in range(min_train, len(df_feat)):
        if idx == min_train or (idx - min_train) % retrain_every == 0:
            pct = idx / len(df_feat) * 100
            print(f"  Retraining at bar {idx}/{len(df_feat)}  ({pct:.1f}%)", end="\r")
            oos_model = CatBoostClassifier(**params_oos)
            train_end = idx - 8  # Prevent target lookahead (target looks 8 bars into the future)
            oos_model.fit(X_all[:train_end], y_all[:train_end], verbose=False)
        probs_oos[idx] = oos_model.predict_proba(X_all[idx].reshape(1, -1))[0, 1]

    print()
    # Restore datetime index from the full feature file
    feat_index_src = pd.read_parquet(FEAT_FULL).index
    if isinstance(feat_index_src, pd.RangeIndex):
        # The full feature file also lacks datetime -- just attach integer index
        df_feat.index = feat_index_src
    else:
        df_feat.index = pd.to_datetime(feat_index_src)
    df_feat["catboost_prob"] = probs_oos
    df_feat.to_parquet(FEAT_PROBS)
    valid = int((~np.isnan(probs_oos)).sum())
    print(f"  [OK] OOS probs saved -- {valid:,} predicted bars")


# ===========================================================================
# STAGE 7 -- Backtest  (Kelly Criterion Sizer)
# ===========================================================================
banner(7, "Backtest  (Kelly Criterion Sizer)")

sys.path.insert(0, "src/backtesting")
from kelly_sizer import KellySizer

df_bt = pd.read_parquet(FEAT_PROBS)
# Restore datetime index if the parquet stored only integer positions
_feat_src = pd.read_parquet(FEAT_FULL)
if not isinstance(df_bt.index, pd.DatetimeIndex):
    try:
        df_bt.index = pd.to_datetime(_feat_src.index)
    except Exception:
        pass  # keep integer index; period display will fall back gracefully
df_bt = df_bt.dropna(subset=["catboost_prob"]).copy()

# Validate that required columns are present
_required = ["catboost_prob", "close", "fwd_8_return", "fwd_1_return", "volatility", "hmm_state"]
_missing  = [c for c in _required if c not in df_bt.columns]
if _missing:
    print(f"  [WARN] Missing columns in probs file: {_missing}")
    print("  Run from stage 1 or 4 to regenerate features, or from stage 6 to regenerate probs.")
    sys.exit(1)

# ── Kelly config ─────────────────────────────────────────────────────────────
KELLY_FRACTION  = 0.25   # quarter Kelly
WIN_LOSS_RATIO  = 1.5    # estimated avg_win / avg_loss for BTC +1.5% signals
FEE             = 0.001  # 0.1 % taker fee (Binance)

# Auto-calibrate threshold: 90th percentile of valid OOS probs.
# Because the target class is very rare (~2 %), the raw CatBoost probs are
# systematically low.  We rank-select the top 10 % of bars (highest model
# confidence) rather than using an absolute cut-off.
_valid_probs = df_bt["catboost_prob"].dropna().values
ENTRY_THRESHOLD = float(np.percentile(_valid_probs, 90))   # top-decile
print(f"  Auto-calibrated entry threshold (p90): {ENTRY_THRESHOLD:.5f}  "
      f"(top 10% of {len(_valid_probs):,} OOS probs, max={_valid_probs.max():.5f})")

# For Kelly, boost win_loss_ratio to reflect that we're selecting only
# the highest-confidence predictions; typical BTC +1.5% trade has
# ~2-3x win/loss when filtered to top-decile signals.
WIN_LOSS_RATIO = 3.0   # avg_win / avg_loss for top-decile BTC signals

sizer = KellySizer(
    max_size=1.0,
    kelly_fraction=KELLY_FRACTION,
    win_loss_ratio=WIN_LOSS_RATIO,
)

# ── Simulation state ─────────────────────────────────────────────────────────
balance      = 1.0
peak_balance = 1.0
current_pos  = 0.0
trade_log    = []
equity_curve = []

print(f"  Kelly fraction  : {KELLY_FRACTION}  (quarter Kelly)")
print(f"  Win/loss ratio  : {WIN_LOSS_RATIO}")
print(f"  Fee per side    : {FEE*100:.2f}%")
print(f"  Entry threshold : {ENTRY_THRESHOLD}")
print(f"  Bars to backtest: {len(df_bt):,}")
print()

for ts, row in df_bt.iterrows():
    prob       = float(row["catboost_prob"])
    regime     = int(row["hmm_state"])
    vol_usd    = float(row["volatility"]) if not np.isnan(row["volatility"]) else None
    close_px   = float(row["close"])
    fwd_1_ret  = float(row["fwd_1_return"])

    if np.isnan(prob):
        prob = 0.0

    # Convert USD volatility to percentage (KellySizer expects ~0.015 = 1.5%)
    if vol_usd and close_px > 0:
        volatility = vol_usd / close_px
    else:
        volatility = 0.015
    if np.isnan(volatility) or volatility <= 0:
        volatility = 0.015

    drawdown = max(0.0, 1.0 - balance / peak_balance)

    # ── Position size decision ────────────────────────────────────────────
    if prob >= ENTRY_THRESHOLD:
        target_pos = sizer.size(prob, regime, volatility, drawdown)
    else:
        target_pos = 0.0

    # ── Execute delta (simulate market order with fee) ────────────────────
    delta = target_pos - current_pos
    if abs(delta) > 0.01:
        fee_cost = abs(delta) * FEE
        balance -= fee_cost
        trade_log.append({
            "ts":      ts,
            "side":    "BUY" if delta > 0 else "SELL",
            "size":    abs(delta),
            "price":   close_px,
            "fee":     fee_cost,
            "prob":    prob,
            "regime":  regime,
            "balance": balance,
        })
        current_pos = target_pos

    # ── Mark-to-market: realise 1-bar return on current position ─────────
    # (Long-only, re-evaluated every bar. Compounding using 1-bar returns prevents double counting)
    if current_pos > 0 and not np.isnan(fwd_1_ret):
        balance *= (1.0 + current_pos * fwd_1_ret)

    if balance > peak_balance:
        peak_balance = balance

    equity_curve.append({"ts": ts, "balance": balance, "pos": current_pos})

# ===========================================================================
# Metrics
# ===========================================================================
eq = pd.DataFrame(equity_curve).set_index("ts")
eq["returns"] = eq["balance"].pct_change().fillna(0)

total_return  = balance - 1.0
n_bars        = len(eq)
bars_per_year = 365 * 24 * 4          # 15-min bars per year
annual_factor = bars_per_year / n_bars
cagr          = (balance ** annual_factor) - 1.0

sharpe_annual = (
    eq["returns"].mean() / eq["returns"].std() * np.sqrt(bars_per_year)
    if eq["returns"].std() > 0 else 0.0
)

rolling_max  = eq["balance"].cummax()
drawdowns    = (eq["balance"] - rolling_max) / rolling_max
max_drawdown = drawdowns.min()

trades_df = pd.DataFrame(trade_log)
n_trades  = len(trades_df)

# Win rate: fraction of BUY entries where fwd_8_return > 0
wins = 0
if n_trades > 0:
    buy_rows = trades_df[trades_df["side"] == "BUY"]
    for _, tr in buy_rows.iterrows():
        try:
            actual_ret = df_bt.at[tr["ts"], "fwd_8_return"]
            if not np.isnan(actual_ret) and actual_ret > 0:
                wins += 1
        except (KeyError, TypeError):
            pass
    win_rate = wins / len(buy_rows) if len(buy_rows) > 0 else 0.0
else:
    win_rate = 0.0

calmar = cagr / abs(max_drawdown) if max_drawdown < 0 else 0.0

period_start = str(eq.index[0])[:19]
period_end   = str(eq.index[-1])[:19]

print("=" * 60)
print("  BACKTEST RESULTS")
print("=" * 60)
print(f"  Period              : {period_start}  to  {period_end}")
print(f"  Bars simulated      : {n_bars:,}")
print(f"  Total trades        : {n_trades}")
print(f"  Buy signals         : {len(trades_df[trades_df['side']=='BUY']) if n_trades > 0 else 0}")
print(f"  Win rate (BUY legs) : {win_rate*100:.1f}%")
print(f"  Total return        : {total_return*100:.2f}%")
print(f"  CAGR                : {cagr*100:.2f}%")
print(f"  Sharpe (annual)     : {sharpe_annual:.3f}")
print(f"  Max drawdown        : {max_drawdown*100:.2f}%")
print(f"  Calmar ratio        : {calmar:.3f}")
print(f"  Final balance       : {balance:.4f}")
print("=" * 60)

# ── Save outputs ─────────────────────────────────────────────────────────────
eq.to_csv("logs/equity_curve.csv")
if n_trades > 0:
    trades_df.to_csv("logs/trade_log.csv", index=False)

print()
print("  Pipeline complete.")
print("  Equity curve -> logs/equity_curve.csv")
if n_trades > 0:
    print("  Trade log    -> logs/trade_log.csv")
