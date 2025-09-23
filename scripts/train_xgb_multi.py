#!/usr/bin/env python
# scripts/train_xgb_multi.py
import argparse, numpy as np, pandas as pd, yaml
from pathlib import Path
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

def safe_spearman(a, b):
    rho, _ = spearmanr(a, b)
    if np.isnan(rho):
        rho, _ = pearsonr(a, b)
    return float(rho)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["xgb","ridge"], default="xgb")
    ap.add_argument("--n-estimators", type=int, default=500)
    ap.add_argument("--max-depth", type=int, default=5)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--subsample", type=float, default=0.8)
    ap.add_argument("--colsample", type=float, default=0.8)
    args = ap.parse_args()

    cfg = yaml.safe_load(open("config.yaml"))
    proc = Path(cfg["data"]["processed_dir"])
    feat = Path(cfg["data"]["features_dir"])

    prices = pd.read_parquet(proc / "prices_processed.parquet")
    feats  = pd.read_parquet(feat / "daily_sentiment_features.parquet").rename(columns={"date_local":"date"})

    # Build targets
    prices["date"] = pd.to_datetime(prices["date"]).dt.date
    prices = prices.sort_values(["ticker","date"])
    prices["ret_cc"]    = prices.groupby("ticker")["close"].pct_change()
    prices["ret_t1_cc"] = prices.groupby("ticker")["ret_cc"].shift(-1)

    # Merge features
    df = (prices.merge(feats, on=["ticker","date"], how="left")
                 .sort_values(["date","ticker"]))
    # Controls
    df["lag1_ret"] = df.groupby("ticker")["ret_cc"].shift(1)

    # Fill NaNs
    fill_cols = ["n_articles","mean_sent","std_sent","max_abs_sent","pos_rate","neg_rate",
                 "mean_sent_r3","mean_sent_r5","n_articles_r3","n_articles_r5","lag1_ret"]
    for c in fill_cols:
        if c in df.columns: df[c] = df[c].fillna(0.0)
    df[fill_cols] = df[fill_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    df = df.dropna(subset=["ret_t1_cc"])

    # Time split by year
    years = pd.to_datetime(df["date"]).dt.year
    train = df[years <= cfg["cv"]["train_end_year"]]
    val   = df[(years > cfg["cv"]["train_end_year"]) & (years <= cfg["cv"]["val_end_year"])]
    test  = df[years >= cfg["cv"]["test_start_year"]]

    if test.empty: raise SystemExit("Empty test slice—adjust CV years or check tickers/features.")

    feat_cols = [c for c in [
        "mean_sent","std_sent","max_abs_sent","n_articles","lag1_ret",
        "pos_rate","neg_rate","mean_sent_r3","mean_sent_r5","n_articles_r3","n_articles_r5"
    ] if c in df.columns]

    Xtr, ytr = train[feat_cols], train["ret_t1_cc"]
    Xva, yva = val[feat_cols],   val["ret_t1_cc"]
    Xte, yte = test[feat_cols],  test["ret_t1_cc"]

    if args.model == "xgb":
        mdl = XGBRegressor(
            n_estimators=args.n_estimators, max_depth=args.max_depth,
            learning_rate=args.lr, subsample=args.subsample, colsample_bytree=args.colsample,
            reg_lambda=1.0, n_jobs=4, tree_method="hist"
        )
    else:
        from sklearn.linear_model import Ridge
        mdl = Ridge(alpha=1.0)

    X_fit = pd.concat([Xtr, Xva], axis=0) if not Xva.empty else Xtr
    y_fit = pd.concat([ytr, yva], axis=0) if not yva.empty else ytr
    mdl.fit(X_fit, y_fit)
    pred = mdl.predict(Xte)

    # Overall metrics
    mse = mean_squared_error(yte, pred)
    ic  = safe_spearman(yte, pred)

    # Daily cross-sectional Rank-IC
    test_out = test[["date","ticker"]].copy()
    test_out["y_true"] = yte.values
    test_out["y_pred"] = pred
    ric = (test_out.groupby("date")
           .apply(lambda g: safe_spearman(g["y_true"], g["y_pred"]))
           .replace([np.inf,-np.inf], np.nan).dropna())
    mean_ric = float(ric.mean()) if not ric.empty else np.nan

    print(f"Features: {len(feat_cols)} -> {feat_cols}")
    print(f"Train/Val/Test rows: {len(Xtr)}/{len(Xva)}/{len(Xte)} | Unique test days: {test_out['date'].nunique()}")
    print(f"Overall Test MSE: {mse:.6f} | IC: {ic:.4f} | Mean Daily Rank-IC: {mean_ric:.4f}")

    # Save predictions
    outp = feat / "test_predictions_multi.parquet"
    test_out.to_parquet(outp, index=False)
    print("Wrote", outp, test_out.shape)

if __name__ == "__main__":
    main()
