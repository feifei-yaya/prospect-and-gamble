import numpy as np
import math
from lottery import create_lottery

def CPT(lottery, gamma, alpha, beta, l):

    # separate gains and losses: 
    gains = ()
    losses = ()

    for pair in lottery:
        if pair[0] < 0:
            losses += (pair, )
        else:
            gains += (pair, )

    g_sum = sum(p_weight(gamma, prob)*pow_value(alpha, beta, l, out) for (out, prob) in gains)
    l_sum = sum(p_weight(gamma, prob)*pow_value(alpha, beta, l, out) for (out, prob) in losses)

    return g_sum + l_sum

def p_weight(gamma, prob):
    """
    Estimated inverse s-shaped curve based on Kahneman and Tversky's CPT paper 
    accounts for human tendency to overweight extreme events with low probability
            
    """
    pg = math.pow(prob, gamma)
    return pg / math.exp((pg + math.pow((1-prob), gamma)), 1/gamma)

def pow_value(alpha, beta, l, x):
    """
    Power value function by KT defining the standard S-shaped curve prospect theory is renowed for. 


    """
    if(x >= 0):
        return math.pow(x, alpha)
    else:
        return -l * math.pow(-x, beta)


def EUT_CARA(lot, a):

    """
    
    Parameters: 
    - lottery: tuple of tuples (payoff, probability)
    - a: float 
    
    """
    
    return sum(CARA(outcome, a)*probability for (outcome, probability) in lot)


def CARA(x, a):

    """

    Parameters: 
    a: 
    
    """

    #note: need controls 
    if a == 0: 
        return x
    return (1-math.exp(-a * x)) / a


def binary_logit(tau, lot_a, lot_b, a):
    """
    Calculates P(B=1) accounting for noise in participant decisions. 
    Participant may choose lottery A even if lottery B has a higher expected value. 

        Parameters: 
        tau: 
        
        """
    v_a = EUT_CARA(lot_a, a)
    v_b = EUT_CARA(lot_b, a)
    return 1/(1+math.exp(-tau*(v_b-v_a)))



#check negative case 
print(math.isfinite(CARA(-10, 0.5)))

lottery = ((0, 0.5), (20, 0.5)) #test fair lottery

print(EUT_CARA(lottery, 0)) # risk neutral; expected = 20*0.5. + 0*0.5 
print(EUT_CARA(lottery, 0.5)) # slightly rsik averse, should be < 10
