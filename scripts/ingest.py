#!/usr/bin/env python
# scripts/ingest.py
# Ingests your local layout:
#   data/FNSPID/Stock_news/All_external.csv
#   data/FNSPID/Stock_news/nasdaq_exteral_data.csv
#   data/FNSPID/Stock_price/*.csv   (after you unzip full_history.zip)
import re, hashlib, glob
from pathlib import Path
import pandas as pd
import yaml
from dateutil import parser as dtparser
import pytz

def _norm(s):
    return re.sub(r"\s+", " ", str(s)).strip() if pd.notna(s) else s

def _sha1(s):
    return hashlib.sha1(str(s).lower().encode("utf-8")).hexdigest() if pd.notna(s) else None

def _to_utc(series):
    # parse to UTC; if time-of-day missing, parser sets midnight—ok for daily modeling
    return pd.to_datetime([dtparser.parse(str(x)) if str(x).lower()!="nan" else None
                           for x in series], utc=True, errors="coerce")

def load_news_one(path, ex_tz):
    df = pd.read_csv(path, low_memory=False)
    cols = {c.lower(): c for c in df.columns}
    # map common FNSPID names → standard
    date  = cols.get("date") or cols.get("datetime") or cols.get("time") or cols.get("timestamp")
    title = cols.get("article_title") or cols.get("title") or cols.get("headline")
    body  = cols.get("article_content") or cols.get("content") or cols.get("text") or cols.get("body")
    tick  = cols.get("stock_symbol") or cols.get("ticker") or cols.get("symbol")
    src   = cols.get("publisher") or cols.get("source")
    url   = cols.get("url") or cols.get("link")

    if not (date and tick and (title or body)):
        raise RuntimeError(f"{path} missing required columns. Got: {list(df.columns)}")

    sub = pd.DataFrame()
    sub["ticker"] = df[tick].astype(str).str.upper().str.strip()
    if title: sub["title"] = df[title].map(_norm)
    if body:  sub["body"]  = df[body].map(_norm)
    if src:   sub["source"]= df[src].astype(str)
    if url:   sub["url"]   = df[url].astype(str)

    sub["news_dt"] = _to_utc(df[date])
    # de-dup: same ticker + same normalized title within same local calendar day
    sub["title_hash"] = sub.get("title","").map(_sha1)
    sub["local_day"] = sub["news_dt"].dt.tz_convert(ex_tz).dt.date
    sub = sub.drop_duplicates(subset=["ticker","title_hash","local_day"]).drop(columns=["local_day"])
    return sub.dropna(subset=["ticker","news_dt"])

def load_prices_folder(folder):
    parts = []
    for fp in glob.glob(str(Path(folder) / "*.csv")):
        try:
            d = pd.read_csv(fp, low_memory=False)
        except Exception as e:
            print(f"[skip price] {fp}: {e}")
            continue
        cols = {c.lower(): c for c in d.columns}
        date  = cols.get("date")
        tick  = cols.get("ticker") or cols.get("symbol") or cols.get("stock_symbol")
        close = cols.get("close") or cols.get("adj close") or cols.get("adj_close")
        if not (date and tick and close):
            print(f"[skip price] {fp}: missing date/ticker/close")
            continue
        sub = pd.DataFrame()
        sub["date"]   = pd.to_datetime(d[date]).dt.date
        sub["ticker"] = d[tick].astype(str).str.upper().str.strip()
        for want, alts in {
            "open": ["open"],
            "high": ["high"],
            "low":  ["low"],
            "close":["close","adj close","adj_close"],
            "volume":["volume"]
        }.items():
            col = next((cols[a] for a in alts if a in cols), None)
            if col: sub[want] = d[col]
        parts.append(sub)
        print(f"[price] {Path(fp).name} -> {sub.shape}")
    if not parts:
        raise RuntimeError(f"No usable price CSVs found in {folder}. Did you unzip full_history.zip?")
    prices = (pd.concat(parts, ignore_index=True)
                .dropna(subset=["date","ticker","close"])
                .sort_values(["ticker","date"])
                .drop_duplicates(subset=["ticker","date"], keep="last"))
    return prices

def main():
    cfg = yaml.safe_load(open("config.yaml"))
    ex_tz  = pytz.timezone(cfg["prediction"]["exchange_tz"])
    proc   = Path(cfg["data"]["processed_dir"]); proc.mkdir(parents=True, exist_ok=True)
    base   = Path("data/FNSPID")

    # NEWS
    news_files = [
        base / "Stock_news" / "All_external.csv",
        base / "Stock_news" / "nasdaq_exteral_data.csv",
    ]
    news_parts = []
    for nf in news_files:
        if nf.exists():
            print(f"[news] loading {nf}")
            news_parts.append(load_news_one(nf, ex_tz))
        else:
            print(f"[warn] not found: {nf}")

    if news_parts:
        news = pd.concat(news_parts, ignore_index=True)
        out = proc / "news_processed.parquet"
        news.to_parquet(out, index=False)
        print("Wrote", out)
    else:
        print("[warn] no news files loaded")

    # PRICES
    price_folder = base / "Stock_price"
    prices = load_prices_folder(price_folder)
    outp = proc / "prices_processed.parquet"
    prices.to_parquet(outp, index=False)
    print("Wrote", outp)

if __name__ == "__main__":
    main()
