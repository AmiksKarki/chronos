#!/usr/bin/env python
# scripts/backtest_ls.py
import argparse, numpy as np, pandas as pd, yaml
from pathlib import Path

def max_drawdown(cumret: pd.Series) -> float:
    peak = cumret.cummax()
    return float((cumret - peak).min())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=float, default=0.2, help="Top quantile to long (e.g., 0.2)")
    ap.add_argument("--bottom", type=float, default=0.2, help="Bottom quantile to short (e.g., 0.2)")
    ap.add_argument("--cost_per_unit_change", type=float, default=0.0005, help="Cost per unit change per asset")
    args = ap.parse_args()

    cfg = yaml.safe_load(open("config.yaml"))
    feat = Path(cfg["data"]["features_dir"])
    pred_path = feat / "test_predictions_multi.parquet"
    if not pred_path.exists(): raise SystemExit("Run train_xgb_multi.py first.")
    df = pd.read_parquet(pred_path).dropna(subset=["y_pred","y_true"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date","ticker"]).reset_index(drop=True)

    dates = sorted(df["date"].unique())
    tickers = sorted(df["ticker"].unique())

    # build positions per day
    pos_list, ret_list = [], []
    prev_pos = {t:0.0 for t in tickers}
    cost_per_day = []

    for d in dates:
        g = df[df["date"]==d]
        g = g.sort_values("y_pred")
        n = len(g)
        if n==0:
            pos_list.append(0.0); ret_list.append(0.0); cost_per_day.append(0.0); continue
        long_names  = set(g.iloc[int((1-args.top)*n):]["ticker"])
        short_names = set(g.iloc[:int(args.bottom*n)]["ticker"])

        # equal-weight within each side; market-neutral
        kL, kS = max(1, len(long_names)), max(1, len(short_names))
        pos = {t: (1.0/kL if t in long_names else (-1.0/kS if t in short_names else 0.0)) for t in tickers}

        # transaction cost from position change
        turnover = np.mean([abs(pos[t] - prev_pos[t]) for t in tickers])
        cost = turnover * args.cost_per_unit_change

        # realized portfolio return = mean(pos_i * y_true_i)
        merge = g[["ticker","y_true"]].copy()
        merge["pos"] = merge["ticker"].map(pos)
        port_ret = float((merge["pos"] * merge["y_true"]).sum())  # sums to 0 exposure by construction

        pos_list.append(port_ret - cost)
        ret_list.append(port_ret)
        cost_per_day.append(cost)
        prev_pos = pos

    pnl_net = np.array(pos_list)
    pnl_gross = np.array(ret_list)
    cum = (1+pnl_net).cumprod() - 1
    mean_daily = float(np.mean(pnl_net))
    vol_daily  = float(np.std(pnl_net) + 1e-12)
    sharpe     = float(np.sqrt(252)*mean_daily/vol_daily)
    dd         = max_drawdown(pd.Series(cum))
    trades     = int(sum(1 for c in cost_per_day if c>0))
    exp_long   = float(np.mean([max(0, x) for x in pnl_gross]))  # crude lens

    # daily rank-IC (diagnostic)
    ric = (df.groupby("date")
           .apply(lambda g: g["y_true"].corr(g["y_pred"], method="spearman"))
           .dropna())
    mean_ric = float(ric.mean()) if not ric.empty else np.nan

    out = pd.DataFrame({"date": dates, "pnl_net": pnl_net, "pnl_gross": pnl_gross, "cost": cost_per_day, "cum_ret": cum})
    outp = feat / "backtest_ls.csv"
    out.to_csv(outp, index=False)

    print(f"Days: {len(dates)} | Trades: {trades} | Top/Bottom: {args.top:.2f}/{args.bottom:.2f} | Cost/unit-change: {args.cost_per_unit_change:g}")
    print(f"Mean daily (net): {mean_daily:.5f} | Sharpe≈ {sharpe:.2f} | MaxDD: {dd:.2%} | Mean Daily Rank-IC: {mean_ric:.3f}")
    print(f"Wrote {outp}")

if __name__ == "__main__":
    main()
