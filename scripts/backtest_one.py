#!/usr/bin/env python
# scripts/backtest_one.py
import pandas as pd, numpy as np, yaml
from pathlib import Path
import argparse

def max_drawdown(series: pd.Series) -> float:
    # series is cumulative return in decimal; return drawdown depth (negative)
    peak = series.cummax()
    dd = (series - peak).min()
    return float(dd)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.0,
                    help="Dead-zone for predictions; flat if |pred| <= threshold")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="Position scale (e.g., 0.5 halves exposure)")
    ap.add_argument("--cost_per_unit_change", type=float, default=0.0005,
                    help="Cost per unit change in position (flip -1→+1 costs 2*cost)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open("config.yaml"))
    feat_dir = Path(cfg["data"]["features_dir"])

    # Read predictions
    if (feat_dir / "test_predictions.parquet").exists():
        pred = pd.read_parquet(feat_dir / "test_predictions.parquet")
    elif (feat_dir / "test_predictions.csv").exists():
        pred = pd.read_csv(feat_dir / "test_predictions.csv", parse_dates=["date"])
    else:
        raise SystemExit("No predictions found. Run scripts/train_eval_one.py first.")

    # Clean/sort
    if not np.issubdtype(pred["date"].dtype, np.datetime64):
        pred["date"] = pd.to_datetime(pred["date"])
    pred = pred.sort_values("date").dropna(subset=["y_pred","y_true"]).reset_index(drop=True)
    if pred.empty:
        raise SystemExit("Empty predictions after cleaning. Nothing to backtest.")

    y_pred = pred["y_pred"].values
    y_true = pred["y_true"].values

    raw_pos = np.where(y_pred >  args.threshold,  1,
              np.where(y_pred < -args.threshold, -1, 0)).astype(float)
    pos = args.scale * raw_pos

    turnover = np.abs(np.diff(np.r_[0.0, pos]))
    cost = turnover * args.cost_per_unit_change

    pnl_gross = pos * y_true
    pnl_net = pnl_gross - cost

    cum = (1.0 + pd.Series(pnl_net)).cumprod() - 1.0
    mean_daily = float(np.mean(pnl_net))
    vol_daily  = float(np.std(pnl_net) + 1e-12)
    sharpe     = float(np.sqrt(252) * mean_daily / vol_daily)
    trades     = int((turnover > 0).sum())
    dd         = max_drawdown(cum)

    mask = (pos != 0) & (y_true != 0)
    hit = float(np.mean(np.sign(pos[mask]) == np.sign(y_true[mask]))) if mask.any() else np.nan
    exposure = float(np.mean(np.abs(pos)))  # average absolute position

    out = pred[["date","ticker"]].copy()
    out["y_pred"]   = y_pred
    out["y_true"]   = y_true
    out["pos"]      = pos
    out["turnover"] = turnover
    out["cost"]     = cost
    out["pnl_gross"]= pnl_gross
    out["pnl_net"]  = pnl_net
    out["cum_ret"]  = cum.values

    out_csv = feat_dir / "backtest_one.csv"
    out.to_csv(out_csv, index=False)

    print(f"Days: {len(pred)} | Trades: {trades} | Exposure(avg): {exposure:.2f}x "
          f"| Threshold: {args.threshold:g} | Scale: {args.scale:g} | Cost/unit-change: {args.cost_per_unit_change:g}")
    print(f"Avg daily (net): {mean_daily:.5f} | Sharpe≈ {sharpe:.2f} | Hit: {hit:.3f} | MaxDD: {dd:.2%}")
    print(f"Wrote {out_csv}")

if __name__ == "__main__":
    main()
