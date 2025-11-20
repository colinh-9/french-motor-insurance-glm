"""
Simple decile validation table.
"""
import pandas as pd
import numpy as np

def deciles(df: pd.DataFrame, score_col: str, actual_col: str | None = None) -> pd.DataFrame:
    _df = df[[score_col]].copy()
    _df = _df.replace([np.inf, -np.inf], np.nan).dropna()
    if _df.empty:
        return pd.DataFrame()
    q = pd.qcut(_df[score_col], 10, labels=False, duplicates="drop")
    df = df.loc[_df.index].copy()
    df["decile"] = 10 - q  # 10 = highest risk
    grp = df.groupby("decile", as_index=False).agg(
        policies=("decile","size"),
        exposure=("exposure","sum"),
        mean_score=(score_col,"mean")
    ).sort_values("decile", ascending=False)
    if actual_col and actual_col in df.columns:
        grp["empirical_pure"] = df.groupby("decile")[actual_col].mean().values
    return grp
