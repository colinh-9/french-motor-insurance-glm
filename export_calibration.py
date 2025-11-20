# export_calibration.py
import argparse, numpy as np, pandas as pd
from pathlib import Path

def _wavg(x, w):
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    return np.average(x[m], weights=w[m]) if m.any() else np.nan

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/processed/freq_with_pred_freq.csv")
    ap.add_argument("--out", default="data/processed/calibration_deciles.csv")
    ap.add_argument("--pred", default="pure_premium_model_cal")  # falls back to pure_premium_model if missing
    ap.add_argument("--paid", default="total_claim_amount")
    ap.add_argument("--exp",  default="exposure")
    ap.add_argument("--bins", type=int, default=10)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    # fallbacks
    if args.pred not in df.columns and "pure_premium_model" in df.columns:
        args.pred = "pure_premium_model"

    need = {args.pred, args.paid, args.exp}
    missing = need - set(df.columns)
    if missing:
        raise SystemExit(f"Missing required columns: {missing}")

    d = df[[args.pred, args.paid, args.exp]].replace([np.inf, -np.inf], np.nan).dropna()
    d = d.loc[d[args.exp] > 0].copy()
    if d.empty:
        raise SystemExit("No rows with finite values and positive exposure.")

    # deciles by predicted PP
    d = d.sort_values(args.pred)
    d["bin"] = pd.qcut(d[args.pred].rank(method="first"),
                       q=min(args.bins, max(1, d.shape[0])),
                       labels=False) + 1

    g = d.groupby("bin").apply(
        lambda g: pd.Series({
            "pred_pp_w": _wavg(g[args.pred], g[args.exp]),
            "actual_pp_w": g[args.paid].sum() / g[args.exp].sum()
        })
    ).reset_index()

    # long format for Tableau
    out_long = pd.melt(
        g, id_vars=["bin"], value_vars=["pred_pp_w","actual_pp_w"],
        var_name="metric", value_name="pure_premium"
    )
    out_long["metric"] = out_long["metric"].map({"pred_pp_w":"Predicted","actual_pp_w":"Actual"})
    out_long["bin_label"] = out_long["bin"].astype(int).astype(str)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out_long.to_csv(args.out, index=False)
    print(f"Wrote {args.out}")

if __name__ == "__main__":
    main()
