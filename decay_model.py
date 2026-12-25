"""Exponential decay model for I-131 and its exact integral.

The mass of I-131 at time t is m(t) = m0 * exp(-k t), with k = ln 2 / t_half.
"""

import math
import numpy as np

# Initial Conditions
Initial_M = 200
t_half = 8.06


def mass(t, m0=Initial_M, half_life=t_half):
    """Return the mass remaining at time t.

    Parameters
    ----------
    t : float
        Time in days.
    m0 : float, optional
        Initial mass in grams (default Initial_M).
    half_life : float, optional
        Half-life in days (default t_half).

    Returns
    -------
    float
        Mass in grams at time t.
    """
    k = math.log(2) / half_life
    return m0 * math.e ** (-k * t)


# Analytical solution for the integral of the mass function
# Calculates the integral of the decay function over the bound [a,b]
def analytical_integral(a, b, m0=Initial_M, half_life=t_half):
    """Return the exact integral of mass(t) from a to b.

    Parameters
    ----------
    a, b : float or numpy.ndarray
        Lower and upper limits in days.
    m0 : float, optional
        Initial mass in grams (default Initial_M).
    half_life : float, optional
        Half-life in days (default t_half).

    Returns
    -------
    float or numpy.ndarray
        Integral in gram-days.
    """
    k = math.log(2) / half_life  # calculate decay constant
    return (m0 / -k) * (np.exp(-k * b) - np.exp(-k * a))
