# export_lift.py
import argparse, numpy as np, pandas as pd
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/processed/freq_with_pred_freq.csv")
    ap.add_argument("--out", default="data/processed/lift_lorenz.csv")
    ap.add_argument("--pred", default="pure_premium_model_cal")
    ap.add_argument("--paid", default="total_claim_amount")
    ap.add_argument("--exp",  default="exposure")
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

    # sort by predicted pure premium, highest risk first
    d = d.sort_values(args.pred, ascending=False)
    d["cum_exp"] = d[args.exp].cumsum()
    d["cum_paid"] = d[args.paid].cumsum()

    total_exp = d[args.exp].sum()
    total_paid = d[args.paid].sum()
    d["cum_exp_share"] = d["cum_exp"] / total_exp
    d["cum_paid_share"] = d["cum_paid"] / total_paid

    out = d[["cum_exp_share", "cum_paid_share"]].copy()
    out["random_baseline"] = out["cum_exp_share"]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote {args.out}")

if __name__ == "__main__":
    main()
