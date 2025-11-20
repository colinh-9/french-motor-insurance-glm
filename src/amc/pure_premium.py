"""
Combine frequency and severity to build pure premium and exports.
"""
import pandas as pd
import numpy as np

def combine(freq_df: pd.DataFrame) -> pd.DataFrame:
    df = freq_df.copy()
    # exp_freq already per unit exposure
    if "pred_severity" not in df.columns or df["pred_severity"].isna().all():
        df["pure_premium_model"] = np.nan
    else:
        df["pure_premium_model"] = df["model_pred_freq"] * df["pred_severity"]
    # empirical (where available)
    if "avg_severity" in df.columns:
        df["pure_premium_empirical"] = np.where(
            (df["claim_nb"] > 0) & df["avg_severity"].notna(),
            (df["claim_nb"]/np.maximum(df["exposure"],1e-8)) * df["avg_severity"],
            np.nan
        )
    return df
