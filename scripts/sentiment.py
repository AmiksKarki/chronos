# src/sentiment.py
#!/usr/bin/env python
import pandas as pd, numpy as np, yaml
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from tqdm import tqdm

def main():
    cfg = yaml.safe_load(open("config.yaml"))
    proc_dir = Path(cfg["data"]["processed_dir"])
    feat_dir = Path(cfg["data"]["features_dir"]); feat_dir.mkdir(parents=True, exist_ok=True)

    news = pd.read_parquet(proc_dir / "news_processed.parquet")
    text = (news.get("title", pd.Series([""]*len(news))).fillna("") + " " +
            news.get("body", pd.Series([""]*len(news))).fillna("").str.slice(0, 500)).str.strip().tolist()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "yiyanghkust/finbert-tone"
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_id).to(device)
    mdl.eval()

    def score(arr, bs=16, max_len=96):
        out = []
        for i in tqdm(range(0, len(arr), bs), desc="FinBERT"):
            enc = tok(arr[i:i+bs], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            with torch.no_grad():
                logits = mdl(**enc).logits
            p = torch.softmax(logits, dim=-1)   # labels: [neutral, positive, negative]
            sent = (p[:,1] - p[:,2]).detach().cpu().numpy()
            out.extend(sent.tolist())
        return out

    news["sent_finbert"] = score(text)

    # Aggregate by local trading day with cutoff
    exchange_tz = cfg["prediction"]["exchange_tz"]
    cutoff_hour = int(cfg["prediction"]["cutoff_hour"])

    news["local_dt"] = news["news_dt"].dt.tz_convert(exchange_tz)
    news["date_local"] = news["local_dt"].dt.date
    news["hour_local"] = news["local_dt"].dt.hour
    use = news["hour_local"] <= cutoff_hour

    daily = (news[use]
        .groupby(["ticker","date_local"])
        .agg(mean_sent=("sent_finbert","mean"),
             std_sent=("sent_finbert","std"),
             max_abs_sent=("sent_finbert", lambda x: float(np.max(np.abs(x)))),
             n_articles=("sent_finbert","size"))
        .reset_index())

    out = feat_dir / "daily_sentiment_features.parquet"
    daily.to_parquet(out, index=False)
    print("Wrote", out)

if __name__ == "__main__":
    main()
