import pandas as pd
import os

print("CWD:", os.getcwd())

freq = pd.read_csv("data/raw/freMTPL2freq.csv")
sev  = pd.read_csv("data/raw/freMTPL2sev.csv")

# --- Frequency Analysis ---
exposure_by_region = (
    freq.groupby("Region")["Exposure"]
    .sum()
    .sort_values(ascending=False)
)

claims_by_region = (
    freq.groupby("Region")["ClaimNb"]
    .sum()
    .sort_values(ascending=False)
)

frequency_by_region = (claims_by_region / exposure_by_region).sort_values(ascending=False)

print("\n--- Exposure by Region ---")
print(exposure_by_region)

print("\n--- Claims by Region ---")
print(claims_by_region)

print("\n--- Frequency by Region ---")
print(frequency_by_region)

# --- Severity Analysis ---

print("\nSeverity file columns:", sev.columns)

# Try to detect the claim amount column
possible_amount_cols = [c for c in sev.columns if "claim" in c.lower() or "amount" in c.lower() or "cost" in c.lower()]
print("Possible claim amount columns:", possible_amount_cols)

# Pick the first matching claim amount column (adjust if needed)
if "ClaimAmount" in sev.columns:
    claim_amt_col = "ClaimAmount"
else:
    claim_amt_col = possible_amount_cols[0]

# Filter to positive-amount claims
sev_nonzero = sev[sev[claim_amt_col] > 0].copy()

# Merge severity with frequency to get Region
sev_with_region = sev_nonzero.merge(
    freq[["IDpol", "Region"]],
    on="IDpol",
    how="left"
)

# Now we can compute severity by Region
severity_by_region = (
    sev_with_region.groupby("Region")[claim_amt_col]
    .mean()
    .sort_values(ascending=False)
)

print("\n--- Severity by Region ---")
print(severity_by_region)

# --- Raw pure premium check ---
raw_pp = (claims_by_region * severity_by_region) / exposure_by_region
raw_pp = raw_pp.sort_values(ascending=False)

print("\n--- Raw Pure Premium (reconstructed) ---")
print(raw_pp)

print("\n--- Dataset Info (freq) ---")
print("Row count:", len(freq))
print("Unique policies:", freq["IDpol"].nunique())
print("Total exposure:", freq["Exposure"].sum())

