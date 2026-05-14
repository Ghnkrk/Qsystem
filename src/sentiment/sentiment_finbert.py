import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'utils'))
from rss_fetcher import fetch_crypto_news

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_name = "ProsusAI/finbert"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)

# Scrape live news (same 6h window)
news_block = fetch_crypto_news(hours_back=12, max_articles=10)
if not news_block:
    print("No news fetched."); exit()

articles = news_block.split("\n---\n")
for art in articles[:10]:
    title = art.strip().split('\n')[0].replace('Title: ', '')
    inputs = tokenizer(title, truncation=True, padding=True, max_length=128, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)
    # FinBERT labels: 0=negative, 1=neutral, 2=positive
    neg, neu, pos = probs[0].cpu().numpy()
    # Composite score: map to [-1, 1]
    score = pos - neg
    print(f"{'📈' if score>0.2 else '📉' if score<-0.2 else '➖'} "
          f"Neg={neg:.2f} Neu={neu:.2f} Pos={pos:.2f}  => score={score:.2f}  | {title[:100]}")