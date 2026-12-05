import math

def cpt(outs, probs, gamma_g, gamma_l, alpha, beta, lam):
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
    # sort as tuples to maintain correct out-prob pairing 
    gains = sorted(((x, p) for x, p in zip(outs, probs) if x >= 0),key=lambda p: p[0], reverse = True)
    losses = sorted(((x, p) for x, p in zip(outs, probs) if x < 0),key=lambda p: p[0])

    # get upper and lower trail probabilities using prefix sums for gains and losses respectively: 
    #gains
    cum_g = 0.0 # cumulative probability
    prev = 0.0
    weights_g = [] # decision weights (pi)

    for event in gains: #move right to left along x axis 
        cum_g += event[1] #add prob
        s = w(cum_g, gamma_g) # subjective prob transformed from cumulative prob 
        weights_g.append(s-prev) # decision weight = w(x_i)-w(x_i+1)
        prev = s

    #losses
    cum_l = 0.0
    prev = 0.0
    weights_l = [] 
    for event in losses:
        cum_l += event[1] 
        s = w(cum_l, gamma_l)  
        weights_l.append(s-prev) 
        prev = s

    # apply decision weights in traditional prospect theory framework separately for gains and losses
    util_g = math.fsum(weights_g[i] * v(gains[i][0], alpha, beta, lam) for i in range(len(gains)))
    util_l = math.fsum(weights_l[i] * v(losses[i][0], alpha, beta, lam) for i in range(len(losses)))

    return util_g + util_l

def w(prob, gamma):
    """
    Calculates subjective probability based on "literal" probability prob. 
    Estimated inverse s-shaped curve based on Kahneman and Tversky's CPT paper 
    accounts for human tendency to overweight extreme events with low probability

    prob (float): upper tail cumulative probability for an event corresponding with input prob 

    gamma (float): 
            
    """

    # cut off prob to 0, 1
    prob = min(max(prob, 0.0), 1.0)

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


def eut_cara(outs, probs, a):
    """
    Parameters: 
    - lottery: tuple of tuples (payoff, probability)
    - a: float 
    
    """
    
    return math.fsum(cara(o, a)*p for (o, p) in zip(outs, probs))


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


def ev(outs, probs):

    return math.fsum(o*p for o, p in zip(outs, probs))


# ====================


# #check negative case 
# print(math.isfinite(cara(-10, 0.5)))

# outs = [0, 20]
# probs = [0.5, 0.5]

# print(eut_cara(lottery, 0)) # risk neutral; expected = 20*0.5. + 0*0.5 
# print(eut_cara(lottery, 0.5)) # slightly rsik averse, should be < 10


# # check special linear CPT case (CPT = EU) - passed! 

# print(cpt(outs, probs, 1, 1, 1, 1) == ev(outs, probs))

# # check cumulative probability distr. of p=0 and p=1 is 0 and 1 respectively (by definition) 
# print(w(2, 0))
# print(w(2, 1))

# a = 0.88 
# b = 0.88
# l = 2.25
# g = 0.65
# lot = ((-50, 0.2), (-10, 0.3), (20, 0.3), (80, 0.2))
# o2 = -50, -10, 20, 80
# p2 = 0.2, 0.3, 0.3, 0.2
# print(cpt(o2, p2, g, a, b, l))
# print(v(-50, a, b, l)*(w(0.2, g)) + v(-10, a, b, l)*(w(0.5, g)-w(0.2, g)) + v(20, a, b, l)*(w(0.5, g)-w(0.2, g)) + v(80, a, b, l)*w(0.2, g))
