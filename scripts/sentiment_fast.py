#!/usr/bin/env python
# scripts/sentiment_fast.py
# Builds daily sentiment features safely + handles date-only stamps.
import argparse
import pandas as pd, numpy as np, yaml
from pathlib import Path
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff-hour", type=int, default=None,
                    help="Market close cutoff (default from config.yaml, usually 16)")
    ap.add_argument("--exchange-tz", type=str, default=None,
                    help="Exchange timezone (default from config.yaml)")
    ap.add_argument("--late-mode", choices=["drop-late","shift-late"], default="shift-late",
                    help="drop-late = exclude news after cutoff; shift-late = assign them to next day (recommended)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open("config.yaml"))
    proc = Path(cfg["data"]["processed_dir"])
    feat = Path(cfg["data"]["features_dir"]); feat.mkdir(parents=True, exist_ok=True)

    news = pd.read_parquet(proc / "news_processed.parquet")
    if news.empty:
        raise SystemExit("news_processed.parquet is empty. Did ingest find any news for your ticker?")

    # -------- Sentiment (VADER) --------
    text = (news.get("title", pd.Series([""]*len(news))).fillna("") + " " +
            news.get("body",  pd.Series([""]*len(news))).fillna("").str.slice(0, 400)).str.strip()
    sia = SentimentIntensityAnalyzer()
    scores = [sia.polarity_scores(t) for t in text]
    news["sent_vader"] = [s["compound"] for s in scores]

    # -------- Time handling --------
    exchange_tz = args.exchange_tz or cfg["prediction"]["exchange_tz"]
    cutoff_hour = int(args.cutoff_hour if args.cutoff_hour is not None else cfg["prediction"]["cutoff_hour"])

    # Convert to exchange-local wall time
    news["local_dt"]   = news["news_dt"].dt.tz_convert(exchange_tz)
    news["date_local"] = news["local_dt"].dt.date
    news["hour_local"] = news["local_dt"].dt.hour
    news["minute_local"] = news["local_dt"].dt.minute
    news["second_local"] = news["local_dt"].dt.second

    # Heuristic for "date-only" rows (parsed as midnight UTC -> tends to be 20:00 prev day in ET):
    # treat them as having unknown time so we DON'T drop them purely due to cutoff.
    missing_time = (news["hour_local"]==0) & (news["minute_local"]==0) & (news["second_local"]==0)

    if args.late_mode == "drop-late":
        # Keep articles with hour <= cutoff OR with missing time-of-day
        use = (news["hour_local"] <= cutoff_hour) | missing_time
        used = news[use].copy()
        used["eff_date"] = used["date_local"]  # effective trading day
    else:
        # SHIFT LATE NEWS FORWARD: assign articles after cutoff to NEXT trading day
        used = news.copy()
        shift_one = (used["hour_local"] > cutoff_hour) & (~missing_time)
        used["eff_date"] = pd.to_datetime(used["date_local"]) + pd.to_timedelta(shift_one.astype(int), unit="D")
        used["eff_date"] = used["eff_date"].dt.date  # back to date

    # -------- Daily aggregates (by effective trading day) --------
    daily = (used.groupby(["ticker","eff_date"])
             .agg(mean_sent=("sent_vader","mean"),
                  std_sent=("sent_vader","std"),
                  max_abs_sent=("sent_vader", lambda x: float(np.max(np.abs(x)))),
                  n_articles=("sent_vader","size"),
                  pos_rate=("sent_vader", lambda x: float((np.array(x) > 0.05).mean())),
                  neg_rate=("sent_vader", lambda x: float((np.array(x) < -0.05).mean())))
             .reset_index()
             .rename(columns={"eff_date":"date_local"}))

    # Rolling features (helps on quiet news days)
    daily = daily.sort_values(["ticker","date_local"])
    for col in ["mean_sent", "n_articles"]:
        daily[f"{col}_r3"] = daily.groupby("ticker")[col].transform(lambda s: s.fillna(0).rolling(3, min_periods=1).mean())
        daily[f"{col}_r5"] = daily.groupby("ticker")[col].transform(lambda s: s.fillna(0).rolling(5, min_periods=1).mean())

    # Save both parquet and csv
    outp = feat / "daily_sentiment_features.parquet"
    daily.to_parquet(outp, index=False)
    daily.to_csv(feat / "daily_sentiment_features.csv", index=False)

    # A tiny summary to sanity-check coverage
    print(f"Wrote {outp} {daily.shape}")
    print("Sample days:", daily.head(3).to_dict(orient="records"))

if __name__ == "__main__":
    main()


# recommended: shift late news to next trading day
# python scripts/sentiment_fast.py --late-mode shift-late

# or the quick, looser baseline: include all same-day news
# python scripts/sentiment_fast.py --cutoff-hour 23 --late-mode drop-late
