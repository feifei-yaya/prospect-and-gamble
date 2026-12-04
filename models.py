import numpy as np
import math
from lottery import create_lottery

def cpt(lottery, gamma, alpha, beta, lam):
    """
    Calculates subjective utility of one lottery choice based on CPT in 5 steps: 
        - classify (out, prob) lottery pairs into gains and losses and sort each tuple by magnitude
        - for each of gains and losses:
            - calculate p_i = P(X >= x_i) for each outcome x_i 
            - get subjective probabilty w(p_i)
            - pi_i = w(p_i) - w(p_i+1) for the decision weights; more accurately considers relative change between two probabilities 
            - find some of weighted values of each value: sum(pi_i * v(x_i))
    """

    # separate gains and losses 
    # to get upper-tail cumulative probabilty, sort gains and losses from greatest to least magnitude of outcome
    gains = sorted(((x, p) for x, p in lottery if x >= 0),key=lambda p: p[0], reverse = True)
    losses = sorted(((x, p) for x, p in lottery if x < 0),key=lambda p: p[0])

    # get upper and lower trail probabilities using prefix sums for gains and losses respectively: 
    
    #gains
    cum_g = 0.0 # cumulative probability
    prev = 0.0
    weights_g = [] # decision weights (pi)

    for event in gains: #move right to left along x axis 
        cum_g += event[1] #add prob
        s = w(cum_g, gamma) # subjective prob transformed from cumulative prob 
        weights_g.append(s-prev) # decision weight = w(x_i)-w(x_i+1)
        prev = s

    #losses
    cum_l = 0.0
    prev = 0.0
    weights_l = [] 
    for event in losses:
        cum_l += event[1] 
        s = w(cum_l, gamma)  
        weights_l.append(s-prev) 
        prev = s

    # apply decision weights in traditional prospect theory framework separately for gains and losses
    util_g = sum(weights_g[i] * v(gains[i][0], alpha, beta, lam) for i in range(len(gains)))
    util_l = sum(weights_l[i] * v(losses[i][0], alpha, beta, lam) for i in range(len(losses)))

    return util_g + util_l

def w(prob, gamma):
    """
    Calculates subjective probability based on "literal" probability prob. 
    Estimated inverse s-shaped curve based on Kahneman and Tversky's CPT paper 
    accounts for human tendency to overweight extreme events with low probability

    ut_prob (float): upper tail cumulative probability for an event corresponding with input prob 

    gamma (float): 
            
    """

    pg = math.pow(prob, gamma)
    return pg / math.pow((pg + math.pow((1-prob), gamma)), 1/gamma)

def v(x, alpha, beta, lam):
    """
    Calculates subjective value for outcome x via power function. 
    This is the standard S-shaped curve prospect theory is renowed for. 

    alpha (float)
    beta (float)
    x (float): outcome of one lottery event 

    """
    if(x >= 0):
        return math.pow(x, alpha)
    else:
        return -lam * math.pow(-x, beta)


def eut_cara(lot, a):

    """
    Parameters: 
    - lottery: tuple of tuples (payoff, probability)
    - a: float 
    
    """
    
    return sum(cara(outcome, a)*probability for (outcome, probability) in lot)


def cara(x, a):

    """
    Parameters: 
    a (float): coefficient of absolute risk aversion; same as Arrow-Pratt
    x (float): outcome of the event 
    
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
        tau (float): 
        lot_a (tuple of tuple): (outcomes, probabilities) in lottery a
        lot_b (tuple of tuple): (outcomes, probabilities) in lottery b
        
        """
    v_a = eut_cara(lot_a, a)
    v_b = eut_cara(lot_b, a)
    return 1/(1+math.exp(-tau*(v_b-v_a)))

def ev(lottery):
    return sum(outcome*probability for outcome, probability in lottery)


# #check negative case 
# print(math.isfinite(cara(-10, 0.5)))

# lottery = ((0, 0.5), (20, 0.5)) #test fair lottery

# print(eut_cara(lottery, 0)) # risk neutral; expected = 20*0.5. + 0*0.5 
# print(eut_cara(lottery, 0.5)) # slightly rsik averse, should be < 10


# # check special linear CPT case (CPT = EU) - passed! 

# print(cpt(lottery, 1, 1, 1, 1) == ev(lottery))

# # check cumulative probability distr. of p=0 and p=1 is 0 and 1 respectively (by definition) 
# print(w(2, 0))
# print(w(2, 1))

# a = 0.88 
# b = 0.88
# l = 2.25
# g = 0.65
# lot = ((-50, 0.2), (-10, 0.3), (20, 0.3), (80, 0.2))
# print(cpt(lot, g, a, b, l))
# print(v(-50, a, b, l)*(w(0.2, g)) + v(-10, a, b, l)*(w(0.5, g)-w(0.2, g)) + v(20, a, b, l)*(w(0.5, g)-w(0.2, g)) + v(80, a, b, l)*w(0.2, g))
