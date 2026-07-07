# QSystem: Leakage-Aware Time-Series Forecasting & Backtesting Pipeline

An end-to-end machine learning pipeline for probabilistic event prediction in noisy time-series environments.  
The project combines statistical feature engineering, unsupervised regime detection, NLP-based sentiment analysis, gradient boosting, and realistic walk-forward evaluation to study predictive signals under transaction-cost-aware conditions.

---

# Overview

QSystem was built as an experimental applied machine learning pipeline focused on:

- Time-series feature engineering
- Regime-aware modeling
- NLP sentiment integration
- Out-of-sample forecasting
- Leakage-aware validation
- Realistic backtesting

The system explores whether weak predictive edges can be extracted from noisy sequential data while avoiding common pitfalls such as temporal leakage, overlapping target contamination, and unrealistic evaluation assumptions.

---

# Pipeline Architecture

```mermaid
graph TD
    A[Historical OHLCV Data] --> B[Feature Engineering]
    B --> C[Regime Detection using HMM]
    C --> D[NLP Sentiment Scoring]
    D --> E[CatBoost Training + Optuna]
    E --> F[Rolling Walk-Forward OOS Prediction]
    F --> G[Backtesting & Evaluation]

    N[News RSS Feeds] --> D
```

---

# Core Components

## 1. Data Ingestion

Historical market data is collected using `ccxt`.

Additional external event data is collected from crypto-focused RSS feeds including:

- CoinDesk
- CoinTelegraph
- CryptoSlate

News entries are timestamp-aligned with the primary time-series before aggregation.

---

# 2. Feature Engineering

The pipeline generates multiple categories of features:

## Technical & Statistical Features

- RSI
- ADX
- Directional movement (`dmp`, `dmn`)
- Rolling volatility
- Volatility z-score
- Log returns
- Volatility term structure (`vol_10`, `vol_30`, `vol_ratio`)

## Flow & Volume Features

- Volume shock detection
- Cumulative Volume Delta (`cvd`)
- Rolling CVD averages

## Regime Features

Latent market regimes inferred using a Gaussian Hidden Markov Model.

## NLP Sentiment Features

Continuous sentiment scores derived from financial news using FinBERT.

---

# 3. Regime Detection using HMM

A Gaussian Hidden Markov Model (`hmmlearn`) is used to cluster the time-series into latent market regimes such as:

- High volatility
- Low volatility
- Directional trending periods

To avoid future-information leakage, features are standardized using expanding-window normalization instead of global dataset statistics.

---

# 4. NLP Sentiment Analysis

The project uses:

- `ProsusAI/finbert`

via Hugging Face Transformers to generate sentiment probabilities from financial news headlines.

News parsing includes:

- Timestamp extraction
- Asset keyword filtering
- Event weighting
- Noise reduction using fluff keyword filtering

Examples of high-impact keywords:

- SEC
- ETF
- Liquidated
- Hacked
- Banned
- Sued

---

# 5. Model Training

The forecasting model uses:

- CatBoostClassifier

with:

- Bayesian hyperparameter optimization using Optuna
- Time-series-aware validation
- Rolling retraining

CatBoost was chosen due to:

- strong tabular performance
- robustness against overfitting
- handling of categorical/state features

---

# 6. Out-of-Sample Probability Generation

Predictions are generated using a rolling walk-forward methodology to simulate real-world inference conditions.

The model periodically retrains using only historically available data.

This avoids:

- future leakage
- hindsight bias
- unresolved-label contamination

---

# 7. Backtesting & Evaluation

The system evaluates probabilistic predictions using an event-driven simulation engine.

Key components include:

- Transaction-cost-aware evaluation
- Dynamic percentile-based entry thresholds
- Fractional Kelly position sizing
- Bar-by-bar compounding using strict 1-step returns

The backtest intentionally prioritizes evaluation realism over exaggerated returns.

### Latest Backtest Performance

![Backtest Report]<img width="4156" height="2969" alt="backtest_report" src="https://github.com/user-attachments/assets/472e2dd8-01b4-4685-b3eb-24fe1970b91f" />


```text
============================================================
  BACKTEST RESULTS
============================================================
  Period              : 2026-03-25 09:00:00  to  2026-05-13 10:30:00
  Bars simulated      : 4,711
  Total trades        : 18
  Buy signals         : 10
  Win rate (BUY legs) : 70.0%
  Total return        : 0.05%
  CAGR                : 0.38%
  Sharpe (annual)     : 1.643
  Max drawdown        : -0.06%
  Calmar ratio        : 6.418
  Final balance       : 1.0005
============================================================
```


---

# Data Leakage Prevention

A major focus of this project was identifying and correcting subtle forms of temporal leakage commonly found in time-series systems.

---

## 1. Overlapping Return Double Counting

### Problem

The initial implementation compounded portfolio balance using multi-step forward returns repeatedly during open positions, causing overlapping returns to be counted multiple times.

This artificially inflated:

- Sharpe ratio
- CAGR
- Total returns

### Fix

The backtest was redesigned to compound strictly using:

- `fwd_1_return`

on a bar-by-bar basis.

This completely removed overlapping return contamination.

---

## 2. Walk-Forward Target Leakage

### Problem

The rolling retraining pipeline initially trained on target variables whose future horizon had not fully resolved.

This caused subtle future leakage during prediction generation.

### Fix

An explicit purge window was introduced:

```python
train_end = idx - forecast_horizon
```

ensuring the model never trains on unresolved future targets.

---

## 3. Global Standardization Leakage

### Problem

Feature normalization initially used dataset-wide statistics:

```python
(X - mean) / std
```

which leaked future distribution information into past observations.

### Fix

Normalization was replaced with:

- expanding-window standardization

ensuring each timestep only uses historically available statistics.

---

# Experimental Research Modules

The repository also contains experimental research modules exploring alternative approaches.

---

## DistilBERT Fine-Tuning

An experimental DistilBERT sentiment classifier was fine-tuned on domain-specific financial text.

Observations:

- unstable class behavior
- biased predictions
- weaker generalization than FinBERT

The project ultimately retained FinBERT due to superior stability and transfer performance.

---

## Reinforcement Learning Position Sizing

The project explored RL-based position sizing and execution policies.

Observed challenges included:

- sparse rewards
- unstable training
- noisy reward landscapes
- degradation under transaction costs

The pipeline ultimately switched to a simpler fractional Kelly sizing approach for greater stability.

---

# Example Evaluation Characteristics

After leakage fixes and realistic evaluation corrections:

- Walk-forward out-of-sample evaluation produced significantly more stable metrics
- Predictive edge remained weak but measurable
- Transaction costs heavily impacted short-timeframe profitability
- Performance became substantially more realistic compared to initial inflated results

The project intentionally prioritizes evaluation rigor over unrealistic backtest performance claims.

---

# Key Lessons Learned

- Evaluation methodology is often more important than model complexity.
- Temporal leakage can completely invalidate time-series results.
- Small predictive edges are highly sensitive to fees and slippage.
- Walk-forward validation is critical for realistic forecasting systems.
- Reinforcement learning in non-stationary environments is difficult without extensive reward engineering.
- Simpler models with disciplined evaluation frequently outperform overly complex pipelines.

---

# Technology Stack

## Core

- Python
- Pandas
- NumPy

## Machine Learning

- CatBoost
- scikit-learn
- Optuna
- hmmlearn

## NLP

- PyTorch
- Hugging Face Transformers
- FinBERT

## Visualization

- Matplotlib

## Data Sources

- ccxt
- RSS feeds

---

# Repository Structure

```text
project/
│
├── data/
├── logs/
├── models/
├── notebooks/
├── experiments/
│   ├── distilbert_sentiment/
│   └── rl_position_sizing/
│
├── src/
│   ├── features/
│   ├── sentiment/
│   ├── models/
│   ├── backtesting/
│   └── utils/
│
├── pipeline.py
├── visualize.py
├── requirements.txt
└── README.md
```

---

# Running the Pipeline

## Run Full Pipeline

```bash
uv run pipeline.py
```

## Run from Specific Stage

```bash
uv run pipeline.py --from-stage 4
```

## Run Backtest Only

```bash
uv run pipeline.py --backtest-only
```

---

# Visualization

Generate a performance report:

```bash
uv run visualize.py
```

Outputs:

- Equity curve
- Drawdown visualization
- Trade statistics
- Backtest summary

Saved to:

```text
logs/backtest_report.png
```

---

# Current Limitations

- Slippage and spread are not fully modeled
- HMM topology is fixed
- FinBERT sentiment aggregation remains relatively simplistic
- Sparse signal environments lead to unstable long-horizon evaluation
- The system remains experimental and is not intended for live trading deployment

---

# Future Improvements

- Online/streaming model updates
- Causal HMM filtering instead of sequence-level Viterbi inference
- Deep temporal embeddings using Transformers/LSTMs
- Ensemble forecasting architectures
- More advanced execution simulation
- Probabilistic calibration improvements
- Better event weighting for NLP signals

---

# Disclaimer

This project was built for machine learning experimentation, evaluation methodology research, and applied data science exploration.

It is NOT intended as financial advice or a production trading system.
