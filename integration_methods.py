"""Numerical integration of the I-131 decay curve.

Hand-written left Riemann, trapezoidal and Simpson's rules, plus wrappers
around SciPy's trapezoid and simpson on the same grid of n intervals.
"""

import numpy as np
from scipy.integrate import trapezoid, simpson

from decay_model import Initial_M, t_half, mass


def left_riemann_sum(a, b, n, m0=Initial_M, half_life=t_half):
    """Approximate the integral of mass(t) on [a, b] with a left Riemann sum.

    Parameters
    ----------
    a, b : float
        Lower and upper limits in days.
    n : int
        Number of intervals.
    m0 : float, optional
        Initial mass in grams.
    half_life : float, optional
        Half-life in days.

    Returns
    -------
    float
        Approximate integral in gram-days.
    """
    dt = (b - a) / n
    result = 0
    for i in range(n):
        result += mass(a + i * dt, m0, half_life) * dt
    return result


# a = 0
# b = 30
# n = 1000


def trapezoidal_sum(a, b, n, m0=Initial_M, half_life=t_half):
    """Approximate the integral of mass(t) on [a, b] with the trapezoidal rule.

    Parameters
    ----------
    a, b : float
        Lower and upper limits in days.
    n : int
        Number of intervals.
    m0 : float, optional
        Initial mass in grams.
    half_life : float, optional
        Half-life in days.

    Returns
    -------
    float
        Approximate integral in gram-days.
    """
    dt = (b - a) / n
    result = 0.5 * dt * (mass(a, m0, half_life) + mass(b, m0, half_life))
    result += sum(mass(a + i * dt, m0, half_life) for i in range(1, n)) * dt
    return result


def simpson_sum(a, b, n, m0=Initial_M, half_life=t_half):
    """Approximate the integral of mass(t) on [a, b] with Simpson's rule.

    n should be even; with odd n the 1-4-2-...-4-1 weights no longer match
    and the result loses accuracy (demonstrated in main_integral.py).

    Parameters
    ----------
    a, b : float
        Lower and upper limits in days.
    n : int
        Number of intervals (even).
    m0 : float, optional
        Initial mass in grams.
    half_life : float, optional
        Half-life in days.

    Returns
    -------
    float
        Approximate integral in gram-days.
    """
    dt = (b - a) / n
    result = mass(a, m0, half_life) + mass(b, m0, half_life)
    for i in range(1, n):
        if i % 2 == 0:  # if even index, multiply by 2
            result += 2 * mass(a + i * dt, m0, half_life)
        else:  # if odd index, multiply by 4
            result += 4 * mass(a + i * dt, m0, half_life)
    result *= dt / 3
    return result


# n intervals = n + 1 sample points, so SciPy is compared
# with the hand-written methods on exactly the same grid
def scipy_trap(a, b, n, m0=Initial_M, half_life=t_half):
    """Integrate mass(t) on [a, b] with scipy.integrate.trapezoid.

    Uses n intervals (n + 1 sample points).

    Returns
    -------
    float
        Approximate integral in gram-days.
    """
    t = np.linspace(a, b, n + 1)
    return trapezoid([mass(ti, m0, half_life) for ti in t], t)


def scipy_simp(a, b, n, m0=Initial_M, half_life=t_half):
    """Integrate mass(t) on [a, b] with scipy.integrate.simpson.

    Uses n intervals (n + 1 sample points).

    Returns
    -------
    float
        Approximate integral in gram-days.
    """
    t = np.linspace(a, b, n + 1)
    return simpson([mass(ti, m0, half_life) for ti in t], t)
