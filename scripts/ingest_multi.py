#!/usr/bin/env python
# scripts/ingest_multi.py
import argparse, re, hashlib
from pathlib import Path
import pandas as pd
import yaml
from dateutil import parser as dtparser
import pytz

def norm(s): import re; import pandas as pd; return re.sub(r"\s+", " ", str(s)).strip() if pd.notna(s) else s
def sha1(s):
    import hashlib, pandas as pd
    return hashlib.sha1(str(s).lower().encode("utf-8")).hexdigest() if pd.notna(s) else None

def pick(cols, *cands):
    low = {c.lower(): c for c in cols}
    for c in cands:
        if c in low: return low[c]
    return None

def parse_utc(series):
    return pd.to_datetime([dtparser.parse(str(x)) if str(x).lower()!="nan" else None],
                          utc=True, errors="coerce")

def read_news_chunked(path, tickers, ex_tz, chunksize=200_000):
    keep = set(tickers)
    out = []
    for ch in pd.read_csv(path, low_memory=False, chunksize=chunksize):
        cols = ch.columns
        date  = pick(cols, "date","datetime","timestamp","time","news_dt","published_at")
        title = pick(cols, "article_title","title","headline")
        body  = pick(cols, "article_content","content","text","body")
        tick  = pick(cols, "stock_symbol","ticker","symbol")
        src   = pick(cols, "publisher","source")
        url   = pick(cols, "url","link")
        if not (date and tick and (title or body)): 
            continue
        ch["__ticker"] = ch[tick].astype(str).str.upper().str.strip()
        ch = ch[ch["__ticker"].isin(keep)]
        if ch.empty: continue
        sub = pd.DataFrame()
        sub["ticker"] = ch["__ticker"]
        if title: sub["title"] = ch[title].map(norm)
        if body:  sub["body"]  = ch[body].map(norm)
        if src:   sub["source"]= ch[src].astype(str)
        if url:   sub["url"]   = ch[url].astype(str)
        sub["news_dt"] = pd.to_datetime([dtparser.parse(str(x)) if str(x).lower()!="nan" else None
                                         for x in ch[date]], utc=True, errors="coerce")
        sub["title_hash"] = sub.get("title","").map(sha1)
        sub["url_hash"]   = sub.get("url","").map(sha1)
        sub["local_day"]  = sub["news_dt"].dt.tz_convert(ex_tz).dt.date
        sub = sub.drop_duplicates(subset=["ticker","local_day","url_hash","title_hash"]).drop(columns=["local_day"])
        out.append(sub.dropna(subset=["news_dt"]))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["ticker","title","body","source","url","news_dt","title_hash","url_hash"]
    )

def read_price_one(price_root: Path, ticker: str) -> pd.DataFrame:
    candidates = [
        price_root / f"{ticker}.csv",
        price_root / "full_history" / f"{ticker}.csv",
    ]
    found = next((p for p in candidates if p.exists()), None)
    if found is None:
        hits = list(price_root.rglob(f"{ticker}.csv"))
        if hits: found = hits[0]
    if found is None:
        print(f"[warn] price file not found for {ticker}"); return pd.DataFrame()
    d = pd.read_csv(found, low_memory=False)
    colmap = {c: c.lower().replace(" ","_") for c in d.columns}
    d = d.rename(columns=colmap)
    if "date" not in d.columns: 
        print(f"[warn] no Date in {found}"); return pd.DataFrame()
    close = "adj_close" if "adj_close" in d.columns else ("close" if "close" in d.columns else None)
    if close is None: 
        print(f"[warn] no Close in {found}"); return pd.DataFrame()
    sub = pd.DataFrame()
    sub["date"] = pd.to_datetime(d["date"]).dt.date
    sub["ticker"]= ticker
    sub["open"]  = d.get("open")
    sub["high"]  = d.get("high")
    sub["low"]   = d.get("low")
    sub["close"] = d[close]
    sub["volume"]= d.get("volume")
    sub = (sub.dropna(subset=["date","close"]).sort_values(["ticker","date"])
             .drop_duplicates(subset=["ticker","date"], keep="last"))
    return sub

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+", required=True, help="List of tickers, e.g. --tickers AAPL MSFT GOOGL META")
    ap.add_argument("--chunksize", type=int, default=200_000)
    args = ap.parse_args()

    cfg = yaml.safe_load(open("config.yaml"))
    ex_tz = pytz.timezone(cfg["prediction"]["exchange_tz"])
    proc  = Path(cfg["data"]["processed_dir"]); proc.mkdir(parents=True, exist_ok=True)
    base  = Path("data/FNSPID")

    # NEWS
    news = pd.DataFrame()
    for nf in [base/"Stock_news"/"All_external.csv", base/"Stock_news"/"nasdaq_exteral_data.csv"]:
        if nf.exists():
            print(f"[news] {nf.name}")
            n = read_news_chunked(nf, args.tickers, ex_tz, chunksize=args.chunksize)
            news = pd.concat([news, n], ignore_index=True)
    if news.empty:
        print("[warn] no news rows found")
    else:
        news.to_parquet(proc/"news_processed.parquet", index=False)
        news.to_csv(proc/"news_processed.csv", index=False)
        print("Wrote", proc/"news_processed.parquet", news.shape)

    # PRICES
    price_root = base / "Stock_price"
    parts = [read_price_one(price_root, t) for t in args.tickers]
    prices = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    if prices.empty:
        raise SystemExit("No price rows found; check your tickers exist in full_history/")
    prices.to_parquet(proc/"prices_processed.parquet", index=False)
    prices.to_csv(proc/"prices_processed.csv", index=False)
    print("Wrote", proc/"prices_processed.parquet", prices.shape)

if __name__ == "__main__":
    main()


# python scripts/ingest_multi.py --tickers AAPL MSFT AMZN GOOGL