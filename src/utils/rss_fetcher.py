import feedparser
from bs4 import BeautifulSoup
from datetime import datetime, timedelta
import time
import re

RSS_FEEDS = [
    "https://cointelegraph.com/rss",
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://cryptoslate.com/feed/"
]

# THE SNIPER MATRIX
TARGET_ASSETS = ["bitcoin", "btc", "tether", "usdt", "binance"]
HIGH_IMPACT_KEYWORDS = ["sec", "etf", "liquidated", "hacked", "sued", "banned", "approved", "inflation", "cpi", "fed", "interest rate"]
FLUFF_KEYWORDS = ["opinion", "analysis", "prediction", "could", "might", "top 10", "altcoin"]

def clean_html(raw_html):
    if not raw_html: return ""
    return BeautifulSoup(raw_html, "html.parser").get_text(separator=" ").strip()

def fetch_crypto_news(hours_back=24, max_articles=10):
    print(f"📡 [Ingestion] Executing Sniper Scrape for BTC/USDT ({hours_back}h)...")
    headlines_and_summaries = []
    cutoff_time = datetime.utcnow() - timedelta(hours=hours_back)
    now = datetime.utcnow()

    for feed_url in RSS_FEEDS:
        try:
            feed = feedparser.parse(feed_url)
            for entry in feed.entries:
                if hasattr(entry, 'published_parsed') and entry.published_parsed:
                    entry_time = datetime.fromtimestamp(time.mktime(entry.published_parsed))
                    
                    if entry_time >= cutoff_time:
                        title = entry.title.lower()
                        summary = clean_html(entry.get('summary', '')).lower()
                        combined_text = title + " " + summary
                        
                        # FILTER 1: Must mention our asset/venue
                        if not any(asset in combined_text for asset in TARGET_ASSETS):
                            continue
                            
                        # FILTER 2: Destroy Fluff
                        if any(fluff in title for fluff in FLUFF_KEYWORDS):
                            continue
                            
                        # FILTER 3: Time Decay Calculation (Age in hours)
                        age_hours = (now - entry_time).total_seconds() / 3600
                        
                        # Add to payload
                        headlines_and_summaries.append({
                            "title": entry.title,
                            "summary": summary[:250],
                            "age_hours": round(age_hours, 1),
                            "impact_bonus": any(kw in combined_text for kw in HIGH_IMPACT_KEYWORDS)
                        })
        except Exception as e:
            continue

    if not headlines_and_summaries:
        return ""

    # Sort by age (newest first)
    headlines_and_summaries.sort(key=lambda x: x["age_hours"])
    
    # Format for the LLM
    formatted_blocks = []
    for item in headlines_and_summaries[:max_articles]:
        impact_flag = "[HIGH IMPACT EVENT] " if item["impact_bonus"] else ""
        formatted_blocks.append(
            f"{impact_flag}Title: {item['title']}\n"
            f"Age: {item['age_hours']} hours ago\n"
            f"Summary: {item['summary']}..."
        )

    return "\n---\n".join(formatted_blocks)