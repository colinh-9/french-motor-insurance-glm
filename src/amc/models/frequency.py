"""
Frequency modeling with GLM (Poisson -> NegBin if overdispersed).
"""
import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from ..config import OVERDISPERSION_THRESHOLD

FREQ_FORMULA = "claim_nb ~ age_band + veh_age_band + area + power_band + veh_brand + bonus_malus + veh_gas + region + np.log(np.maximum(density, 1))"

def fit_frequency(df: pd.DataFrame, overdispersion_threshold: float = OVERDISPERSION_THRESHOLD):
    # ensure exposure positive
    exposure = np.maximum(df["exposure"].values, 1e-8)
    # Poisson first
    model_pois = smf.glm(FREQ_FORMULA, data=df, family=sm.families.Poisson(), offset=np.log(exposure)).fit()
    overdisp = model_pois.deviance / model_pois.df_resid if model_pois.df_resid > 0 else 1.0
    use_nb = overdisp > overdispersion_threshold
    if use_nb:
        nb_family = sm.families.NegativeBinomial(alpha=1.0)  # alpha can be tuned
        model_nb = smf.glm(FREQ_FORMULA, data=df, family=nb_family, offset=np.log(exposure)).fit()
        pred_lambda = model_nb.predict(df) / exposure  # per unit exposure
        return {"model":"negbin","fit":model_nb,"overdispersion":overdisp,"pred_freq":pred_lambda}
    else:
        pred_lambda = model_pois.predict(df) / exposure
        return {"model":"poisson","fit":model_pois,"overdispersion":overdisp,"pred_freq":pred_lambda}
