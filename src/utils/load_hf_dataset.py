import os
from datasets import load_dataset
_root = os.path.join(os.path.dirname(__file__), '..', '..')
ds = load_dataset("SahandNZ/cryptonews-articles-with-price-momentum-labels")
df = ds['train'].to_pandas()
df[['datetime','text','label']].to_csv(os.path.join(_root, 'data/news_labeled.csv'), index=False)
print(f"Rows: {len(df)}, Pos ratio: {df['label'].mean():.2f}")