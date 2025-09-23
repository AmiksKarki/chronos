# src/train.py
#!/usr/bin/env python
import pandas as pd, numpy as np, yaml
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
import xgboost as xgb

def main():
    cfg = yaml.safe_load(open("config.yaml"))
    proc_dir = Path(cfg["data"]["processed_dir"])
    feat_dir = Path(cfg["data"]["features_dir"])

    prices = pd.read_parquet(proc_dir / "prices_processed.parquet")
    feats = pd.read_parquet(feat_dir / "daily_sentiment_features.parquet")

    prices["date"] = pd.to_datetime(prices["date"]).dt.date
    prices = prices.sort_values(["ticker","date"])
    prices["ret_cc"] = prices.groupby("ticker")["close"].pct_change()
    prices["ret_t1_cc"] = prices.groupby("ticker")["ret_cc"].shift(-1)

    feats = feats.rename(columns={"date_local":"date"})
    df = prices.merge(feats, on=["ticker","date"], how="left").sort_values(["ticker","date"])

    # simple control
    df["lag1_ret"] = df.groupby("ticker")["ret_cc"].shift(1)
    for c in ["n_articles","mean_sent","std_sent","max_abs_sent"]:
        df[c] = df[c].fillna(0.0)

    df = df.dropna(subset=["ret_t1_cc"])
    years = pd.to_datetime(df["date"]).year

    train_mask = years <= cfg["cv"]["train_end_year"]
    val_mask   = (years > cfg["cv"]["train_end_year"]) & (years <= cfg["cv"]["val_end_year"])
    test_mask  = years >= cfg["cv"]["test_start_year"]

    features = ["mean_sent","std_sent","max_abs_sent","n_articles","lag1_ret"]
    X_train, y_train = df.loc[train_mask, features], df.loc[train_mask, "ret_t1_cc"]
    X_val,   y_val   = df.loc[val_mask,   features], df.loc[val_mask,   "ret_t1_cc"]
    X_test,  y_test  = df.loc[test_mask,  features], df.loc[test_mask,  "ret_t1_cc"]

    if cfg["model"]["type"] == "ridge":
        mdl = Ridge(alpha=1.0)
        mdl.fit(pd.concat([X_train,X_val]), pd.concat([y_train,y_val]))
        pred = mdl.predict(X_test)
    else:
        params = cfg["model"]["xgb_params"]
        mdl = xgb.XGBRegressor(**params)
        mdl.fit(pd.concat([X_train,X_val]), pd.concat([y_train,y_val]))
        pred = mdl.predict(X_test)

    mse = mean_squared_error(y_test, pred)
    ic = pd.Series(pred).corr(pd.Series(y_test), method="spearman")
    print(f"Test MSE: {mse:.6f}")
    print(f"Test IC (Spearman): {ic:.4f}")

    out = df.loc[test_mask, ["ticker","date"]].copy()
    out["y_true"] = y_test.values
    out["y_pred"] = pred
    out_path = feat_dir / "test_predictions.parquet"
    out.to_parquet(out_path, index=False)
    print("Wrote", out_path)

if __name__ == "__main__":
    main()
