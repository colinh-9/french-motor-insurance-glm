"""
Project configuration values and bin edges.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# defaults (override via CLI if needed)
OVERDISPERSION_THRESHOLD = 1.5  # deviance/df above this -> use NegBin

# binning
AGE_BINS = [17, 25, 35, 45, 55, 65, 75, 120]
VEH_AGE_BINS = [-1e9, 1, 3, 5, 10, 15, 1e9]
POWER_BINS = [-1e9, 5, 7, 9, 12, 1e9]
DENSITY_BINS = [-1e9, 100, 500, 2_000, 10_000, 1e9]
