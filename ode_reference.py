"""Reference solutions for the I-131 decay chain.

Closed-form solution and SciPy solve_ivp.

These use the constants in ode_params and are what the Euler and RK4
results are checked against.
"""

import numpy as np
from scipy.integrate import solve_ivp

from ode_params import m_init, decay1, decay2, branching_ratio


# Exact (closed-form) solution of the decay chain on any time grid
def exact_solution(t):
    """Return the exact masses of I-131, Xe-131m and Xe-131 at times t.

    Parameters
    ----------
    t : float or numpy.ndarray
        Time(s) in days.

    Returns
    -------
    tuple
        (m1, m2, m3) in grams, with the same shape as t.
    """
    m1 = m_init * np.exp(-decay1 * t)
    m2 = (branching_ratio * decay1 * m_init / (decay2 - decay1)) * (
        np.exp(-decay1 * t) - np.exp(-decay2 * t)
    )
    m3 = m_init - m1 - m2
    return m1, m2, m3


# Comparison of RK4 & Euler to Scipy's solve_ivp
# has to be in a different format to work with solve_ivp :(
def ODES(t, y):
    """Right-hand side of the decay-chain ODEs in the form solve_ivp expects.

    Parameters
    ----------
    t : float
        Time in days (unused; the system is autonomous).
    y : sequence of float
        Current masses [m1, m2, m3] in grams.

    Returns
    -------
    list of float
        Time derivatives [dm1, dm2, dm3] in grams per day.
    """
    m1, m2, m3 = y
    dm1 = -decay1 * m1
    dm2 = branching_ratio * decay1 * m1 - decay2 * m2
    dm3 = (1 - branching_ratio) * decay1 * m1 + decay2 * m2
    return [dm1, dm2, dm3]


# SciPy's adaptive RK45 solver, reporting its answer at the times in t_eval.
# Its accuracy is set by rtol/atol, not by dt
def scipy_solution(t_eval):
    """Solve the decay chain with SciPy's adaptive RK45 solver.

    Parameters
    ----------
    t_eval : numpy.ndarray
        Times (days) at which to report the solution; the integration runs
        from t_eval[0] to t_eval[-1].

    Returns
    -------
    numpy.ndarray
        Array of shape (3, len(t_eval)) holding m1, m2 and m3.
    """
    sol = solve_ivp(
        ODES,
        (t_eval[0], t_eval[-1]),
        [m_init, 0, 0],
        t_eval=t_eval,
        method="RK45",
        rtol=1e-10,
        atol=1e-12,
    )
    return sol.y
