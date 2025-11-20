"""
Severity modeling with GLM (Gamma, log link) on observed average severities.
"""
import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf

SEV_FORMULA = "avg_severity ~ age_band + veh_age_band + area + power_band + veh_brand + veh_gas + region + np.log(np.maximum(density, 1))"

def prepare_severity_input(freq_df: pd.DataFrame, sev_agg: pd.DataFrame | None):
    df = freq_df.copy()
    if sev_agg is None:
        df["avg_severity"] = np.nan
        return df, None
    df = df.merge(sev_agg, on="idpol", how="left")
    df["total_claim_amount"] = df["total_claim_amount"].fillna(0.0)
    df["avg_severity"] = np.where(df["claim_nb"] > 0, df["total_claim_amount"]/np.maximum(df["claim_nb"],1), np.nan)
    return df, "avg_severity"

def fit_severity(df_with_avg: pd.DataFrame):
    train = df_with_avg.loc[(df_with_avg["avg_severity"].notna()) & (df_with_avg["avg_severity"] > 0)].copy()
    if len(train) < 50:
        # too few to model robustly; fallback to overall mean
        overall = float(train["avg_severity"].mean()) if len(train) else float("nan")
        df_with_avg["pred_severity"] = overall
        return {"model":"mean_fallback","fit":None,"pred_severity":df_with_avg["pred_severity"].values}
    fam = sm.families.Gamma(link=sm.families.links.log())
    fit = smf.glm(SEV_FORMULA, data=train, family=fam).fit()
    df_with_avg["pred_severity"] = np.exp(fit.predict(df_with_avg))  # inverse of log-link
    return {"model":"gamma_glm","fit":fit,"pred_severity":df_with_avg["pred_severity"].values}
