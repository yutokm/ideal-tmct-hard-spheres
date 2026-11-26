"""Exponents a and b of the beta relaxation from the exponent parameter lambda:
    Gamma(1-a)^2/Gamma(1-2a) = lambda = Gamma(1+b)^2/Gamma(1+2b)."""
from scipy.optimize import brentq
from scipy.special import gamma


def exponents(lam):
    a = brentq(lambda x: gamma(1 - x) ** 2 / gamma(1 - 2 * x) - lam, 1e-6, 0.5 - 1e-9)
    b = brentq(lambda x: gamma(1 + x) ** 2 / gamma(1 + 2 * x) - lam, 1e-6, 1.0)
    return a, b
