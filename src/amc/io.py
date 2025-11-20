"""
I/O utilities and basic cleaning.
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from typing import Optional, Tuple, Dict

REQUIRED_FREQ = {"idpol","claim_nb","exposure"}

def _std_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    df.columns = [c.replace("claimnb","claim_nb") for c in df.columns]
    return df

def load_frequency(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = _std_cols(df)
    missing = REQUIRED_FREQ - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    # types
    df["idpol"] = df["idpol"].astype(str)
    df["claim_nb"] = pd.to_numeric(df["claim_nb"], errors="coerce").fillna(0.0)
    df["exposure"] = pd.to_numeric(df["exposure"], errors="coerce").fillna(0.0)
    # optional columns
    for cat in ["area","veh_brand","veh_gas","region"]:
        if cat in df.columns:
            df[cat] = df[cat].astype("category")
    for num in ["veh_power","veh_age","driv_age","bonus_malus","density"]:
        if num in df.columns:
            df[num] = pd.to_numeric(df[num], errors="coerce")
    return df

def load_severity(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = _std_cols(df)
    # guess amount column
    cand = [c for c in ["claim_amount","claimamount","amount","amt"] if c in df.columns]
    if not cand:
        raise ValueError("Severity file needs an amount column (e.g., ClaimAmount).")
    amount_col = cand[0]
    if "idpol" not in df.columns:
        raise ValueError("Severity file must have IDpol.")
    df["idpol"] = df["idpol"].astype(str)
    df["_amount"] = pd.to_numeric(df[amount_col], errors="coerce").fillna(0.0)
    return df[["idpol","_amount"]]

def aggregate_severity(sev: pd.DataFrame) -> pd.DataFrame:
    return sev.groupby("idpol", as_index=False)["_amount"].sum().rename(columns={"_amount":"total_claim_amount"})
