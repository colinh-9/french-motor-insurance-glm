"""
Feature engineering (binning).
"""
import pandas as pd
import numpy as np
from .config import AGE_BINS, VEH_AGE_BINS, POWER_BINS, DENSITY_BINS

def add_bins(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "driv_age" in out.columns:
        out["age_band"] = pd.cut(out["driv_age"], bins=AGE_BINS, right=True, include_lowest=True)
    if "veh_age" in out.columns:
        out["veh_age_band"] = pd.cut(out["veh_age"], bins=VEH_AGE_BINS, right=True, include_lowest=True)
    if "veh_power" in out.columns:
        out["power_band"] = pd.cut(out["veh_power"], bins=POWER_BINS, right=True, include_lowest=True)
    if "density" in out.columns:
        out["density_band"] = pd.cut(out["density"], bins=DENSITY_BINS, right=True, include_lowest=True)
    return out
