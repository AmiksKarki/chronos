# src/backtest.py
#!/usr/bin/env python
import pandas as pd, numpy as np, yaml
from pathlib import Path

def main():
    cfg = yaml.safe_load(open("config.yaml"))
    feat_dir = Path(cfg["data"]["features_dir"])
    pred = pd.read_parquet(feat_dir / "test_predictions.parquet")

    pred["date"] = pd.to_datetime(pred["date"]).dt.date
    pred = pred.dropna(subset=["y_pred","y_true"])

    pred["rank"] = pred.groupby("date")["y_pred"].rank(method="first", pct=True)
    long  = pred[pred["rank"] >= 0.9]
    short = pred[pred["rank"] <= 0.1]

    ls = (long.groupby("date")["y_true"].mean() - short.groupby("date")["y_true"].mean()).dropna().sort_index()
    cost_per_day = 0.002  # 20 bps round-trip (toy)
    net = ls - cost_per_day

    cum = (1 + net).cumprod() - 1
    sharpe = np.sqrt(252) * net.mean() / (net.std() + 1e-9)

    print(f"Daily mean (net): {net.mean():.5f}, Sharpe (approx): {sharpe:.2f}")
    out = pd.DataFrame({"date": net.index, "ls_net": net.values, "cum_ret": cum.values})
    out_path = feat_dir / "backtest_ls.csv"
    out.to_csv(out_path, index=False)
    print("Wrote", out_path)

if __name__ == "__main__":
    main()
