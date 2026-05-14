import pandas as pd
import numpy as np
import torch
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm

_root = os.path.join(os.path.dirname(__file__), '..', '..')

# ── Load FinBERT ───────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").to(device)
model.eval()
labels = ['positive', 'negative', 'neutral']

# ── Load news ──────────────────────────────────
news = pd.read_csv(os.path.join(_root, 'data/news_labeled.csv'), parse_dates=['datetime'])
news = news.dropna(subset=['text'])
news['text'] = news['text'].astype(str).str[:512]  # truncate

# ── Compute sentiment per article ──────────────
scores = []
batch_size = 32
for i in tqdm(range(0, len(news), batch_size), desc="Scoring news"):
    batch = news.iloc[i:i+batch_size]
    inputs = tokenizer(list(batch['text']), truncation=True, padding=True, max_length=128, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    idx_pos = labels.index('positive')
    idx_neg = labels.index('negative')
    batch_scores = probs[:, idx_pos] - probs[:, idx_neg]
    scores.extend(batch_scores)
news['sentiment'] = scores

# ── Aggregate to 15‑min bars ───────────────────
news['bar_ts'] = news['datetime'].dt.floor('15min')
sentiment_bars = news.groupby('bar_ts')['sentiment'].mean().reset_index()
sentiment_bars.rename(columns={'sentiment': 'news_sentiment'}, inplace=True)

# ── Merge with existing features ───────────────
features = pd.read_parquet(os.path.join(_root, 'data/features/btc_features_hmm.parquet'))
features.index = pd.to_datetime(features.index)
features['bar_ts'] = features.index.floor('15min')
sentiment_bars['bar_ts'] = pd.to_datetime(sentiment_bars['bar_ts'])
merged = features.merge(sentiment_bars, on='bar_ts', how='left')
merged['news_sentiment'] = merged['news_sentiment'].fillna(0)  # no news → neutral
merged.drop(columns=['bar_ts'], inplace=True)
merged.to_parquet(os.path.join(_root, 'data/features/btc_features_full.parquet'))
print(f"✅ Full feature set saved. Shape: {merged.shape}")