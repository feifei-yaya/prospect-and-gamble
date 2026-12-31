import polars as pl
import math
import numpy as np
from models import *
from scipy.optimize import minimize

rng = np.random.default_rng(42) 


def monte_carlo(num_sims, num_ppl, df_ref, params):
    
    a, alpha, beta, gg, gl, lam, tau = params

    # true parameters for all games 
    utils_eut = add_utils_eut(df_ref, a)
    utils_cpt = add_utils_cpt(df_ref, alpha, beta, gg, gl, lam)

    #stochastic choice
    b_probs_eut = get_stochastic_probs(utils_eut, tau, "eut")
    b_probs_cpt = get_stochastic_probs(utils_cpt, tau, "cpt")

    for i in range(num_sims): 
        choices_eut = simulate_choices(b_probs_eut, num_ppl)
        guesses_eut = { # to test if they converge to same result 
                        [0.005, 0.5], 
                        [0.01, 1.0],
                        [0.02, 2.0],
                        [0.03, 0.2]
                    }
        params_eut = (nll_eut, guesses_eut, (a, tau), df_ref, choices_eut)

        choices_cpt = simulate_choices(b_probs_cpt, num_ppl)
        guesses_cpt = {
                            (0.75, 0.75, 0.50, 0.50, 1.50, 0.2),
                            (0.88, 0.88, 0.61, 0.69, 2.25, 0.5),
                            (0.98, 0.98, 0.80, 0.80, 3.00, 1.0),
                            (0.40, 0.88, 0.50, 0.69, 2.25, 0.5),
                    }
        params_cpt  = (nll_cpt, guesses_cpt, (alpha, beta, gg, gl, lam, tau), df_ref, choices_cpt)

    
def MLE(nll_f, guesses, params, df_ref, df_choices):
    results = []
    for x0 in guesses: 
        result = minimize(
            nll_f,
            x0=x0,
            args=(params, df_ref, df_choices)
        )
        results.append(result)

    best_result = min(results, key=lambda r: r.fun)

    # return convergence result with the least loss (nll > 0)
    return best_result.x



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


def simulate_choices(df_pb, num_ppl):
    """
    Simulates one iteration of MC binary choice sbetween lottery A and lottery B. 
    Calculates P(B=1) accounting for noise in participant decisions. 
    Participant may choose lottery A even if lottery B has a higher expected value. 
    Reference DataFrame with stochastic probabilities is kept separate for convenience. 

        Parameters: 
        n (integer): number of simulated participants 
        df_pb (DataFrame): reference dataframe with lottery value, prob pairs and stochastic probabilities
        tau (float): noise control parameter (higher = more noise)

        Outputs: 
        df_pb (DataFrame): stochastic choice model probabilities for each lottery pair 
        df_choices_eut (nx210 DataFrame): n participant lottery choices (0=A, 1=B) for each of 210 games 
        df_choices_cpt
        """
    
    # random binary decision from Bernoulli distribution for each lottery for n participants
    # n columns by 210 games (decision per participant)  
    # clip float noise 

    # for each game, compile stochastic choice probabilities in a list - this part 
    p_eut = np.asarray(df_pb["probs_eut"], dtype="float")
    p_eut = np.clip(p_eut, 1e-12, 1 - 1e-12)

    p_cpt = np.asarray(df_pb["probs_cpt"], dtype="float")
    p_cpt = np.clip(p_cpt, 1e-12, 1 - 1e-12)

    choices_eut = pl.from_numpy(np.random.binomial(1, p_eut, size=(num_ppl, len(p_eut))))
    choices_cpt = pl.from_numpy(np.random.binomial(1, p_cpt, size=(num_ppl, len(p_cpt))))

    print("choices simulated for eut and cpt.")
    return choices_eut, choices_cpt

def get_stochastic_probs(df_values, tau, theory):
    """
    Returns DataFrame with stochastic choice probability of choosing lottery B for each game under EUT and CPT. 
    """
    
    tasks = [
        (f"{theory}_va", f"{theory}_vb", f"b_{theory}"),
    ]
    df_pb = df_values.with_columns(
        pl.struct(
            pl.col(b).alias("v_b"),
            pl.col(a).alias("v_a")
        ).map_elements( #eut decision for each pair 
            lambda pair: 1/(1+math.exp(-tau*pair["v_b"]-pair["v_a"]))
        ).alias(name)
        for (a, b, name) in tasks
    )
    print("stochastic probabilities calculated.")

    return df_pb

def add_utils_eut(df_ref, a):

    """
        Calculates v_a and v_b fro the stochastic choice model using EUT for each of 210 games. 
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
    df_values= df_ref.with_columns(exprs)
    print("got added:", type(df_values))
    return df_values


def add_utils_cpt(df_ref, alpha, beta, gg, gl, lam):
    """
        Calculates v_a and v_b fro the stochastic choice model using CPT for each of 210 games. 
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
    df_values = df_ref.with_columns(exprs)
    print("got added:", type(df_values))
    return df_values


