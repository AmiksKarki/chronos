
#!/usr/bin/env python
# Cleans and aligns raw FNSPID news + prices into processed parquet tables.
import pandas as pd, numpy as np, yaml, re, hashlib
from pathlib import Path
from datetime import datetime
import pytz

cfg = yaml.safe_load(open("config.yaml"))
raw_dir = Path(cfg["data"]["raw_dir"])
proc_dir = Path(cfg["data"]["processed_dir"]); proc_dir.mkdir(parents=True, exist_ok=True)

EX_TZ = pytz.timezone(cfg["prediction"]["exchange_tz"])

def norm_text(s):
    if pd.isna(s): return s
    s = re.sub(r"\s+", " ", str(s)).strip()
    return s

def hash_headline(s):
    if pd.isna(s): return None
    return hashlib.sha1(s.lower().encode("utf-8")).hexdigest()

# ---- Load sample news/prices (adjust filenames to the dataset keys) ----
# You will need to examine the raw files and set the correct file names here.
news_files = list(raw_dir.glob("*.parquet"))
if not news_files:
    raise SystemExit("No raw parquet files found. Run scripts/download_data.py first.")

# For illustration, read any file that looks like news; adapt filter logic:
news = pd.read_parquet(news_files[0])
print("Loaded news shape:", news.shape)

# Expect columns like: ['datetime', 'ticker', 'title', 'body', 'source', ...]
# You must adapt the following mapping to the dataset's actual schema.
colmap = {
    "datetime": "news_dt",
    "ticker": "ticker",
    "title": "title",
    "text": "body",
    "source": "source",
}
for k,v in colmap.items():
    if k not in news.columns:
        print(f"[WARN] Column '{k}' not found in news. Please map to actual column names.")
news = news.rename(columns={k:v for k,v in colmap.items() if k in news.columns})

# Basic cleaning
for c in ["title", "body"]:
    if c in news.columns:
        news[c] = news[c].map(norm_text)

# Timestamp to exchange tz
if "news_dt" in news.columns:
    news["news_dt"] = pd.to_datetime(news["news_dt"], utc=True, errors="coerce").dt.tz_convert(EX_TZ)

# Deduplicate near-duplicates by normalized title hash within ±1 day
if "title" in news.columns:
    news["title_hash"] = news["title"].map(hash_headline)
    news = news.drop_duplicates(subset=["ticker","title_hash"])

# Save minimally processed news
news_out = proc_dir / "news_processed.parquet"
news.to_parquet(news_out, index=False)
print("Wrote", news_out)

# ---- Prices ----
# Similarly, adapt to dataset schema for prices.
price_file = None
for p in news_files:
    if "price" in p.name.lower():
        price_file = p; break
if price_file is None:
    print("[WARN] Could not auto-detect prices file. Update scripts/preprocess.py to point to your prices parquet.")
else:
    prices = pd.read_parquet(price_file)
    # Expect columns like: date, ticker, open, high, low, close, adj_close, volume
    # Ensure date is timezone-naive local exchange date
    if "date" in prices.columns:
        prices["date"] = pd.to_datetime(prices["date"]).dt.date
    prices_out = proc_dir / "prices_processed.parquet"
    prices.to_parquet(prices_out, index=False)
    print("Wrote", prices_out)
