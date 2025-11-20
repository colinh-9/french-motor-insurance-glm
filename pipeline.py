# pipeline.py — frequency GLM (with auto dummy data if file missing)
import argparse, numpy as np, pandas as pd
import statsmodels.api as sm, statsmodels.formula.api as smf
from pathlib import Path

OVERDISPERSION_THRESHOLD = 1.5

def std_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    df.columns = [c.replace("claimnb", "claim_nb") for c in df.columns]
    return df

def norm_id(s):
    s = s.astype(str).str.strip()
    s = s.str.replace(r'\.0$', '', regex=True)  # drop trailing .0
    s = s.str.lstrip('0')                       # drop leading zeros
    return s.mask(s.eq(''), '0')

def load_freq(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Frequency file not found: {p}")

    df = std_cols(pd.read_csv(p))
    req = {"idpol","claim_nb","exposure"}
    missing = req - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["idpol"] = norm_id(df["idpol"])
    df["claim_nb"] = pd.to_numeric(df["claim_nb"], errors="coerce").fillna(0.0)
    df["exposure"] = pd.to_numeric(df["exposure"], errors="coerce").fillna(0.0)

    for c in ["driv_age","bonus_malus","density"]:
        if c in df.columns: df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["area","veh_brand","veh_gas","region"]:
        if c in df.columns: df[c] = df[c].astype("category")
    return df


def add_bins(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "driv_age" in out.columns:
        out["age_band"] = pd.cut(out["driv_age"], [17,25,35,45,55,65,75,120], include_lowest=True)
    return out

def make_formula(df: pd.DataFrame, target: str) -> str:
    terms = []
    if "age_band" in df.columns: terms.append("C(age_band)")
    if "area" in df.columns:     terms.append("C(area)")
    if "bonus_malus" in df.columns: terms.append("bonus_malus")
    if "density" in df.columns:  terms.append("np.log(np.maximum(density,1))")
    return f"{target} ~ " + (" + ".join(terms) if terms else "1")

def fit_frequency(df: pd.DataFrame):
    exposure = np.maximum(df["exposure"].to_numpy(), 1e-8)
    formula = make_formula(df, "claim_nb")
    pois = smf.glm(formula, data=df, family=sm.families.Poisson(), offset=np.log(exposure)).fit()
    overdisp = pois.deviance/pois.df_resid if pois.df_resid>0 else 1.0
    model = pois
    if overdisp > OVERDISPERSION_THRESHOLD:
        model = smf.glm(formula, data=df, family=sm.families.NegativeBinomial(alpha=1.0),
                        offset=np.log(exposure)).fit()
    mu = model.predict(df, offset=np.log(exposure))
    df["model_pred_freq"] = mu / exposure
    return model, overdisp, df

def load_aggregate_severity(path: str):
    """Read claim-level severity file and aggregate to policy level."""
    from pathlib import Path
    import pandas as pd

    p = Path(path)
    if not p.exists():
        return None  # skip if you don't have a severity file

    sev = pd.read_csv(p)
    sev.columns = [c.strip().lower() for c in sev.columns]
    if "idpol" not in sev.columns:
        raise ValueError("Severity file must include IDpol.")

    # find a claim amount column
    for c in ["claim_amount", "claimamount", "amount", "amt"]:
        if c in sev.columns:
            amount_col = c
            break
    else:
        raise ValueError("No claim amount column found (e.g., ClaimAmount).")

    sev["_amount"] = pd.to_numeric(sev[amount_col], errors="coerce").fillna(0.0)
    grp = (
        sev.groupby("idpol")["_amount"]
           .agg(sev_paid_count="size", total_claim_amount="sum")
           .reset_index()
    )
    grp["idpol"] = norm_id(grp["idpol"])
    return grp
def fit_severity(df):
    """
    Fit Gamma(log-link) GLM for average severity on rows with observed severity.
    If too few positives, fall back to overall mean.
    Expects df to already have: avg_severity and the same predictors we used for frequency.
    """
    import numpy as np
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    train = df.loc[(df["avg_severity"].notna()) & (df["avg_severity"] > 0)].copy()
    if len(train) < 100:
        overall = float(train["avg_severity"].mean()) if len(train) else np.nan
        df["pred_severity"] = overall
        return {"model": None, "used": "mean_fallback", "n_train": len(train)}, df

    # reuse the same style of RHS as frequency (categoricals + numerics)
    terms = []
    for c in ["age_band", "veh_age_band", "power_band", "area", "veh_brand", "veh_gas", "region"]:
        if c in df.columns:
            terms.append(f"C({c})")
    if "bonus_malus" in df.columns:
        terms.append("bonus_malus")
    if "density" in df.columns:
        terms.append("np.log(np.maximum(density, 1))")
    rhs = " + ".join(terms) if terms else "1"

    fam = sm.families.Gamma(link=sm.families.links.log())
    fit = smf.glm(f"avg_severity ~ {rhs}", data=train, family=fam).fit()

    # predict mean severity on all rows (inverse of log-link is exp on the linear predictor)
    df["pred_severity"] = fit.predict(df)
    return {"model": fit, "used": "gamma_glm", "n_train": len(train)}, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq", default="data/raw/freMTPL2freq.csv", help="path to frequency CSV")
    ap.add_argument("--outdir", default="data/processed")
    args = ap.parse_args()

    df = load_freq(args.freq)
    df = add_bins(df)
    # --- Ensure age_band exists (handles drivage or driv_age) ---
    if "age_band" not in df.columns:
        if "drivage" in df.columns:
            df["age_band"] = pd.cut(df["drivage"],
                                    [17, 25, 35, 45, 55, 65, 75, 120],
                                    include_lowest=True)
        elif "driv_age" in df.columns:
            df["age_band"] = pd.cut(df["driv_age"],
                                    [17, 25, 35, 45, 55, 65, 75, 120],
                                    include_lowest=True)
    # Attach severity (claim amounts) aggregated to policy level
    sev = load_aggregate_severity("data/raw/freMTPL2sev.csv")
    if sev is not None:
        df = df.merge(sev, on="idpol", how="left")
        df["total_claim_amount"] = df["total_claim_amount"].fillna(0.0)
        df["sev_paid_count"] = df["sev_paid_count"].fillna(0).astype(int)
        # average paid severity per reported claim (only where claims exist)
        df["avg_severity"] = np.where(
            df["claim_nb"] > 0,
            df["total_claim_amount"] / np.maximum(df["claim_nb"], 1),
            np.nan
        )
        sev_info, df = fit_severity(df)
        model, overdisp, df = fit_frequency(df)

        # Combine to pure premium (per policy-year)
        df["pure_premium_model"] = df["model_pred_freq"] * df["pred_severity"]
        # --- portfolio calibration (align predicted to actual paid) ---
        pred_total_paid = (df['pure_premium_model'] * df['exposure']).sum()
        actual_total_paid = df['total_claim_amount'].sum()
        cal = (actual_total_paid / pred_total_paid) if pred_total_paid > 0 else 1.0
        print(f"Calibration factor (paid/pred) = {cal:.4f}")

        df['pred_severity_cal'] = df['pred_severity'] * cal
        df['pure_premium_model_cal'] = df['model_pred_freq'] * df['pred_severity_cal']

        # (optional sanity print)
        tot_exp = df['exposure'].sum()
        print('Calibrated pred pure premium (portfolio):',
              (df['pure_premium_model_cal'] * df['exposure']).sum() / tot_exp)
        print('Empirical pure premium (portfolio, paid):',
              actual_total_paid / tot_exp)

        # Empirical pure premium where observed (for sanity checks)
        df["pure_premium_empirical"] = np.where(
            (df["claim_nb"] > 0) & df["avg_severity"].notna(),
            (df["claim_nb"] / np.maximum(df["exposure"], 1e-8)) * df["avg_severity"],
            np.nan
        )

    model, overdisp, df = fit_frequency(df)

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / "freq_with_pred_freq.csv"
    df.to_csv(out, index=False)

    print(f"Saved {out}")
    print(f"Overdispersion ≈ {overdisp:.2f}")
    print(model.summary().as_text()[:900])

if __name__ == "__main__":
    main()
