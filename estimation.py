import polars as pl
import math
import numpy as np
from simulations import *

# negative log likelihood are calculated separately for eut and cpt in order to use scikit.optimize.minimize

def nll_eut(params, df_ref, df_choices):
    """
    df_choices: binary DataFrame with columns as games and rows as players. 1 denotes choosing lottery B and 0 denotes choosing lottery A.  
    
    """
    # test candidate params 
    a, tau = params
    utils_eut = add_utils_eut(df_ref, a)
    b_probs_eut = get_stochastic_probs(utils_eut, tau, "eut")

    n = df_choices.height # num participants 

    # recalculate for each new simulation 
    chose_B = (df_choices.select(pl.all().sum())
               .to_numpy()
               .flatten()
               ) # number of patients who chose B for each lottery

    # vector containing probability of choosing B under eut and cpt for each game
    p_eut = b_probs_eut.get_column("b_eut").to_numpy()

    # get negative log likelihood
    eut_sum = calculate_nll(p_eut, chose_B, n)
    return eut_sum

def nll_cpt(params, df_ref, df_choices):
    # candidate params 
    alpha, beta, gg, gl, lam, tau = params

    utils_cpt = add_utils_cpt(df_ref, alpha, beta, gg, gl, lam)
    b_probs_cpt = get_stochastic_probs(utils_cpt, tau, "cpt")

    n = df_choices.height 

    chose_B = (df_choices.select(pl.all().sum())
               .to_numpy()
               .flatten()
               ) 

    # vector containing probability of choosing B under eut and cpt for each game
    p_cpt = b_probs_cpt.get_column("b_cpt").to_numpy()

    # get negative log likelihood
    cpt_sum = calculate_nll(p_cpt, chose_B, n)
    return cpt_sum


def calculate_nll(probs, chose_B, n):
    np.clip(probs, 1e-12, 1 - 1e-12)
    return -np.sum(
        (n - chose_B) * np.log1p(-probs)
        + chose_B * np.log(probs)
    )