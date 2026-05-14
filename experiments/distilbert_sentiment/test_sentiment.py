import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import sys
sys.path.insert(0, 'scripts')  # reuse your existing RSS fetcher
from scripts.rss_fetcher import fetch_crypto_news

# 1. Load model + tokenizer
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DistilBertForSequenceClassification.from_pretrained('models/sentiment_v2/final').to(device)
tokenizer = DistilBertTokenizerFast.from_pretrained('models/sentiment_v2/final')

# 2. Scrape current headlines (via your sniper matrix)
news_block = fetch_crypto_news(hours_back=18, max_articles=10)  # adjust as needed
if not news_block:
    print("No recent crypto news found. Try later.")
    exit()

# 3. Split into individual headlines (each article is a separate inference)
articles = news_block.split("\n---\n")
scores = []
for art in articles[:10]:  # test up to 10
    # Extract the title part for clean input
    lines = art.strip().split('\n')
    title = lines[0].replace('Title: ', '') if len(lines) > 0 else art
    # Tokenize
    inputs = tokenizer(title, truncation=True, padding='max_length', max_length=128, return_tensors='pt').to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=1)
    # Map: 0=NEGATIVE, 1=POSITIVE
    neg_prob = probs[0][0].item()
    pos_prob = probs[0][1].item()
    sentiment = pos_prob - neg_prob  # -1 to 1 scale
    scores.append((title[:100], sentiment))

# 4. Show results
print("\n🔍 Live Sentiment Test Results:")
for title, score in scores:
    direction = "📈 Bullish" if score > 0.2 else ("📉 Bearish" if score < -0.2 else "➖ Neutral")
    print(f"{direction} ({score:.2f}) | {title}")

print("\n🤔 Inspect the scores above. Do they make sense for *immediate* BTC/USDT price impact?")
print("If every headline gets the same score or clearly wrong calls, we retrain with a time split.")