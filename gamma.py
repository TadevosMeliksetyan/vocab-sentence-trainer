import math
from torch.distributions import Gamma


g = Gamma(concentration=2.0, rate=2.41)   # concentration = α, rate = β


def prior_from_halflife(h=1, alpha=2.0): # I choose a simple alpha for prior
    """h is the half-life: the number of days after which the probability
of forgetting a word reaches 50%. For example, h=1 means that after
one day there is a 50% chance that you will forget the word."""
    
    beta = round(h / (2**(1/alpha) - 1), 2)
    return alpha, beta

# print(prior_from_halflife(1, 2))  # -> Gamma(2, 2.41)

def moment_1(alpha, beta):
    """Firs moment (E[λ]) of Gamma(a,b) is a/b"""
    mom_1 = (alpha/beta) 
    return mom_1

def moment_2(alpha, beta): 
    """Second moment (E[λ^2]) of Gamma(a,b) is Γ(a+2)/(Γ(a)b^2) = a(a+1)/b^2 
    """
    mom_2 = alpha*(alpha+1) / beta**2          
    return mom_2          

def give_posterior(alpha, beta, delta, remember=None):
    """This fnction gives us a posterior probability, 
    alpha is concentration, beta is the accumulated days 
    and delta is the days that passed after the last repitition"""

    if remember:
        return alpha, beta+delta 

    if not remember:
        #in these case we solve difference of two Gamma distributions
        #but we need to combine them into one Gamma distribution
        p = (beta/(beta+delta))**alpha 
        new_mom_1 = 1/(1-p) * moment_1(alpha, beta) - p/(1-p) * moment_1(alpha,(beta+delta))
        new_mom_2 = 1/(1-p) * moment_2(alpha, beta) - p/(1-p) * moment_2(alpha,(beta+delta))
        new_var = new_mom_2 - new_mom_1 **2
        #because mean = a/b, and variance = a/b^2 = mean * 1/b => b = mean/variance
        new_beta = new_mom_1 / new_var 
        #mean = a/b => a = mean * b
        new_alpha = new_mom_1 * new_beta
        return new_alpha, new_beta

def recall_now(alpha, beta, t):
    recal = (beta/(beta+t))**alpha
    return recal

