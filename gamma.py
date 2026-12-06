import math
from torch.distributions import Gamma


g = Gamma(concentration=2.0, rate=2.41)   # concentration = α, rate = β


def prior_from_halflife(h, alpha=2.0): # I choose a simple alpha for prior
    beta = round(h / (2**(1/alpha) - 1), 2)
    return alpha, beta

print(prior_from_halflife(1, 2))  # -> Gamma(2, 2.41)

def give_posterior(alpha, beta, delta, remember=None):
    """this fnction gives us a posterior probability, 
    alpha is concentration, beta is the accumulated days 
    and delta is the days that passed after the last repitition"""

    if remember:
        return Gamma(2, beta+delta) 

    if not remember:
        ...  