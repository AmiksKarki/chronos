#!/usr/bin/env python
# scripts/train_eval_one.py
import pandas as pd, numpy as np, yaml
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from scipy.stats import spearmanr, pearsonr

# Load config and paths
cfg = yaml.safe_load(open("config.yaml"))
proc = Path(cfg["data"]["processed_dir"])
feat = Path(cfg["data"]["features_dir"])

# Read data
prices = pd.read_parquet(proc / "prices_processed.parquet")
feats  = pd.read_parquet(feat / "daily_sentiment_features.parquet").rename(columns={"date_local": "date"})

# Prep prices & target
prices["date"] = pd.to_datetime(prices["date"]).dt.date
prices = prices.sort_values(["ticker", "date"])
prices["ret_cc"]    = prices.groupby("ticker")["close"].pct_change()
prices["ret_t1_cc"] = prices.groupby("ticker")["ret_cc"].shift(-1)

# Merge features
df = (prices.merge(feats, on=["ticker","date"], how="left")
            .sort_values(["ticker","date"]))

# Controls & sanitation
df["lag1_ret"] = df.groupby("ticker")["ret_cc"].shift(1)

# Fill NaNs for all features we may use
fill_cols = ["n_articles","mean_sent","std_sent","max_abs_sent","pos_rate","neg_rate",
             "mean_sent_r3","mean_sent_r5","n_articles_r3","n_articles_r5","lag1_ret"]
for c in fill_cols:
    if c in df.columns:
        df[c] = df[c].fillna(0.0)

# guard against inf/-inf
fc = [c for c in fill_cols if c in df.columns]
df[fc] = df[fc].replace([np.inf, -np.inf], np.nan).fillna(0.0)

# Keep rows with a valid target
df = df.dropna(subset=["ret_t1_cc"])

# Time split
years = pd.to_datetime(df["date"]).dt.year
train = df[years <= cfg["cv"]["train_end_year"]]
val   = df[(years > cfg["cv"]["train_end_year"]) & (years <= cfg["cv"]["val_end_year"])]
test  = df[years >= cfg["cv"]["test_start_year"]]

# Fallback split if test is empty (tiny windows)
if test.empty and not df.empty:
    unique_dates = pd.Series(pd.to_datetime(df["date"]).unique()).sort_values()
    k = max(1, int(0.2 * len(unique_dates)))
    test_dates = set(unique_dates.iloc[-k:].dt.date)
    test = df[df["date"].isin(test_dates)]
    remain = df[~df["date"].isin(test_dates)]
    train, val = remain, remain.iloc[0:0]

# Features
feat_cols = [c for c in [
    "mean_sent","std_sent","max_abs_sent","n_articles","lag1_ret",
    "pos_rate","neg_rate",
    "mean_sent_r3","mean_sent_r5","n_articles_r3","n_articles_r5"
] if c in df.columns]

Xtr, ytr = train[feat_cols], train["ret_t1_cc"]
Xva, yva = val[feat_cols],   val["ret_t1_cc"]
Xte, yte = test[feat_cols],  test["ret_t1_cc"]

X_fit = pd.concat([Xtr, Xva], axis=0) if not Xva.empty else Xtr
y_fit = pd.concat([ytr, yva], axis=0) if not yva.empty else ytr

if X_fit.empty or Xte.empty:
    raise SystemExit("Not enough data after splitting to train/test. Adjust CV years or ticker.")

# Model (Ridge remains a simple, robust baseline)
mdl = Ridge(alpha=1.0)
mdl.fit(X_fit, y_fit)
pred = mdl.predict(Xte)

# Metrics
mse = mean_squared_error(yte, pred)
rho, _ = spearmanr(yte, pred)
if np.isnan(rho):
    rho, _ = pearsonr(yte, pred)
ic = rho
acc = (np.sign(pred) == np.sign(yte)).mean()

print(f"Feat cols: {len(feat_cols)} -> {feat_cols}")
print(f"Train/Val/Test sizes: {Xtr.shape[0]}/{Xva.shape[0]}/{Xte.shape[0]}")
print(f"Test MSE: {mse:.6f} | IC: {ic:.4f} | Direction Acc: {acc:.3f}")

# Save predictions
out = test[["ticker", "date"]].copy()
out["y_true"] = yte.values
out["y_pred"] = pred
out_pq  = feat / "test_predictions.parquet"
out_csv = feat / "test_predictions.csv"
out.to_parquet(out_pq, index=False)
out.to_csv(out_csv, index=False)
print("Wrote", out_pq, out.shape)
