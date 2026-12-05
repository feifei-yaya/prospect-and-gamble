import polars as pl
import math
import numpy as np
from models import *



def simulate_choices(df_ref, n, tau):
    """
    Simulates binary choice sbetween lottery A and lottery B. 
    Calculates P(B=1) accounting for noise in participant decisions. 
    Participant may choose lottery A even if lottery B has a higher expected value. 
    Reference DataFrame with stochastic probabilities is kept separate for convenience. 

        Parameters: 
        n (integer): number of simulated participants 
        df_ref (DataFrame): reference v_a and v_b values calculated for each lottery pair via utils_eut and utils_cpt
        tau (float): noise control parameter (higher = more noise)

        Outputs: 
        df_pb (DataFrame): stochastic choice model probabilities for each lottery pair 
        df_choices_eut (30xn DataFrame): n participant lottery choices (0=A, 1=B) for each of 30 games 
        df_choices_cpt
        """

    # calculate stochastic probabilities 
    tasks = [
        ("eut_a", "eut_b", "probs_eut"),
        ("cpt_a", "cpt_b", "probs_cpt"),
    ]
    df_pb = df_ref.with_columns(
        pl.struct(
            pl.col(b).alias("v_b"),
            pl.col(a).alias("v_a")
        ).map_elements( #eut decision for each pair 
            lambda pair: 1/(1+math.exp(-tau*pair["v_b"]-pair["v_a"]))
        ).alias(name)
        for (a, b, name) in tasks
    
    )

    print("stochastic probabilities calculated.")

    # draw from Bernoulli distribution for each lottery for n participants
    # n columns by 30 games (decision per participant)

    # clip float noise 
    p_eut = np.asarray(df_pb["probs_eut"], dtype="float")
    p_eut = np.clip(p_eut, 0.0, 1.0)

    p_cpt = np.asarray(df_pb["probs_cpt"], dtype="float")
    p_cpt = np.clip(p_cpt, 0.0, 1.0)

    choices_eut = pl.from_numpy(np.random.binomial(1, p_eut, size=(n, len(p_eut))))
    choices_cpt = pl.from_numpy(np.random.binomial(1, p_cpt, size=(n, len(p_cpt))))

    print("choices simulated for eut and cpt.")
    return df_pb, choices_eut, choices_cpt


def utils_eut(df, a):

    """
        Calculates v_a and v_b fro the stochastic choice model using EUT for each of 30 games. 
    """
    
    pairs = [
        ("outcomes_a", "probs_a", "eut_a"),
        ("outcomes_b", "probs_b", "eut_b"),
    ]
    exprs = [
        pl.struct(
            pl.col(outs).alias("outcomes"),
            pl.col(probs).alias("probabilities"),
        )
        .map_elements(
            lambda s: eut_cara(s["outcomes"], s["probabilities"], a),
            return_dtype=pl.Float64,
        )
        .alias(name)
        for outs, probs, name in pairs
    ]
    df_added = df.with_columns(exprs)
    print("got added:", type(df_added))
    return df_added


def utils_cpt(df, gg, gl, alpha, beta, lam):
    """
        Calculates v_a and v_b fro the stochastic choice model using CPT for each of 30 games. 
    """
    pairs = [
        ("outcomes_a", "probs_a", "cpt_a"),
        ("outcomes_b", "probs_b", "cpt_b"),
    ]
    exprs = [
        pl.struct(
            pl.col(outs).alias("outcomes"),
            pl.col(probs).alias("probabilities"),
        )
        .map_elements(
            lambda s: cpt(s["outcomes"], s["probabilities"], gg, gl, alpha, beta, lam),
            return_dtype=pl.Float64,
        )
        .alias(name)
        for outs, probs, name in pairs
    ]
    df_added = df.with_columns(exprs)
    print("got added:", type(df_added))
    return df_added