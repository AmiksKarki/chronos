#!/usr/bin/env python
# scripts/ingest_one.py
import argparse, re, hashlib, glob
from pathlib import Path
import pandas as pd
import yaml
from dateutil import parser as dtparser
import pytz

def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip() if pd.notna(s) else s

def sha1(s):
    return hashlib.sha1(str(s).lower().encode("utf-8")).hexdigest() if pd.notna(s) else None

def pick(cols, *cands):
    low = {c.lower(): c for c in cols}
    for c in cands:
        if c in low:
            return low[c]
    return None

def parse_utc(series):
    return pd.to_datetime(
        [dtparser.parse(str(x)) if str(x).lower() != "nan" else None for x in series],
        utc=True, errors="coerce"
    )

def read_news_chunked(path, ticker, ex_tz, include_src=None, start=None, end=None, chunksize=200_000):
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
        ch = ch[ch["__ticker"] == ticker]
        if include_src and src:
            ch = ch[ch[src].astype(str).isin(include_src)]
        if ch.empty:
            continue

        sub = pd.DataFrame()
        sub["ticker"] = ch["__ticker"]
        if title: sub["title"] = ch[title].map(norm)
        if body:  sub["body"]  = ch[body].map(norm)
        if src:   sub["source"]= ch[src].astype(str)
        if url:   sub["url"]   = ch[url].astype(str)
        sub["news_dt"] = parse_utc(ch[date])

        # optional date filter (UTC)
        if start: sub = sub[sub["news_dt"] >= pd.Timestamp(start, tz="UTC")]
        if end:   sub = sub[sub["news_dt"] <= pd.Timestamp(end,   tz="UTC")]

        # de-dupe per local day, prefer URL if present
        sub["title_hash"] = sub.get("title","").map(sha1)
        sub["url_hash"]   = sub.get("url","").map(sha1)
        sub["local_day"]  = sub["news_dt"].dt.tz_convert(ex_tz).dt.date
        sub = sub.drop_duplicates(subset=["ticker","local_day","url_hash","title_hash"]).drop(columns=["local_day"])
        out.append(sub.dropna(subset=["news_dt"]))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["ticker","title","body","source","url","news_dt","title_hash","url_hash"]
    )

def read_prices_for_ticker(price_root: Path, ticker: str) -> pd.DataFrame:
    candidates = [
        price_root / f"{ticker}.csv",
        price_root / "full_history" / f"{ticker}.csv",
    ]
    found = None
    for p in candidates:
        if p.exists():
            found = p; break
    if found is None:
        hits = list(price_root.rglob(f"{ticker}.csv"))
        if hits: found = hits[0]
    if found is None:
        raise SystemExit(f"Could not find a price file for {ticker} under {price_root}")

    df = pd.read_csv(found, low_memory=False)
    colmap = {c: c.lower().replace(" ", "_") for c in df.columns}
    df = df.rename(columns=colmap)
    if "date" not in df.columns:
        raise SystemExit(f"{found} has no 'Date' column")

    close_col = "adj_close" if "adj_close" in df.columns else ("close" if "close" in df.columns else None)
    if close_col is None:
        raise SystemExit(f"{found} missing Close/Adj Close columns")

    out = pd.DataFrame()
    out["date"]   = pd.to_datetime(df["date"]).dt.date
    out["ticker"] = ticker
    out["open"]   = df.get("open")
    out["high"]   = df.get("high")
    out["low"]    = df.get("low")
    out["close"]  = df[close_col]
    out["volume"] = df.get("volume")
    out = (out.dropna(subset=["date","close"])
              .sort_values(["ticker","date"])
              .drop_duplicates(subset=["ticker","date"], keep="last"))
    print(f"[price] using {found.name} -> {out.shape}")
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="AAPL")
    ap.add_argument("--start",  default=None, help="UTC start date (YYYY-MM-DD)")
    ap.add_argument("--end",    default=None, help="UTC end date (YYYY-MM-DD)")
    ap.add_argument("--include-source", action="append", help="Only keep these news sources (can repeat)")
    ap.add_argument("--chunksize", type=int, default=200_000)
    args = ap.parse_args()

    cfg = yaml.safe_load(open("config.yaml"))
    ex_tz = pytz.timezone(cfg["prediction"]["exchange_tz"])
    proc_dir = Path(cfg["data"]["processed_dir"]); proc_dir.mkdir(parents=True, exist_ok=True)
    base = Path("data/FNSPID")

    # NEWS (two known files; OK if some missing)
    news = pd.DataFrame()
    for nf in [base/"Stock_news"/"All_external.csv", base/"Stock_news"/"nasdaq_exteral_data.csv"]:
        if nf.exists():
            print(f"[news] scanning {nf} for {args.ticker} …")
            n = read_news_chunked(nf, args.ticker, ex_tz,
                                  include_src=args.include_source,
                                  start=args.start, end=args.end,
                                  chunksize=args.chunksize)
            news = pd.concat([news, n], ignore_index=True)
    if news.empty:
        print(f"[warn] no news found for {args.ticker}")
    else:
        outp = proc_dir / "news_processed.parquet"
        news.to_parquet(outp, index=False)
        news.to_csv(proc_dir / "news_processed.csv", index=False)
        print("Wrote", outp, news.shape)

    # PRICES
    prices = read_prices_for_ticker(base / "Stock_price", args.ticker)
    outpp = proc_dir / "prices_processed.parquet"
    prices.to_parquet(outpp, index=False)
    prices.to_csv(proc_dir / "prices_processed.csv", index=False)
    print("Wrote", outpp, prices.shape)

if __name__ == "__main__":
    main()
