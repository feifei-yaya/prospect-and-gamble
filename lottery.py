import math

lotteryA = ((20, 0.6), (0, 0.5))
lotteryB = ((8, 1))

outcomesA = [20, 0]
probabilitiesA = [0.5, 0.5]


def expected_value(lottery):
    return sum(outcome*probability for outcome, probability in lottery)


def create_lottery(outcomes, probabilities):
    """
    Create and validate a lottery.

    Parameters
    ----------
    outcomes : list[float]
        Possible monetary outcomes.
    probabilities : list[float]
        Probability of each outcome.

    Returns
    -------
    tuple of tuples
        Validated lottery representation.
    """

    # check validity 
    if any(p < 0 or p > 1 for p in probabilities):
        raise ValueError("ERROR: Probabilities must be between 0 and 1.")
    if not math.isclose(sum(probabilities), 1, rel_tol=1e-09,  abs_tol = 0.0):
        raise ValueError ("ERROR: Probabilities do not sum to 1.")
    if len(probabilities) != len(outcomes):
        raise ValueError("ERROR: Probabilities do not match outcomes.")

    # construct lottery
    return tuple(
        (x, p) for x, p in zip(outcomes, probabilities)
    )
