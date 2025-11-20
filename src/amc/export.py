"""
Export helpers.
"""
from pathlib import Path
import pandas as pd

def ensure_parent(path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)

def to_csv(df: pd.DataFrame, path: str | Path):
    ensure_parent(path)
    df.to_csv(path, index=False)
    return str(path)
