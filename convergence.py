"""Helpers for measuring and plotting convergence rates on log-log axes."""

import numpy as np
import matplotlib.pyplot as plt


# Truncation scaling: fit a straight line to log(error) vs log(n).
# The slope p gives error ∝ n^p
# (expected: -1 Riemann, -2 trapezoid, -4 Simpson)
def fitted_slope(n_list, errors):
    """Fit log10(error) = slope * log10(n) + intercept.

    Parameters
    ----------
    n_list : sequence of int
        Numbers of intervals.
    errors : sequence of float
        Absolute errors at each n.

    Returns
    -------
    tuple of float
        (slope, intercept) of the fitted line.
    """
    slope, intercept = np.polyfit(np.log10(n_list), np.log10(errors), 1)
    return slope, intercept


def plot_with_fit(n_list, errors, style, name):
    """Plot errors against n on log-log axes with a dotted fitted line.

    Parameters
    ----------
    n_list : sequence of int
        Numbers of intervals.
    errors : sequence of float
        Absolute errors at each n.
    style : str
        Matplotlib format string for the data points.
    name : str
        Legend label; the fitted slope is appended.

    Returns
    -------
    float
        The fitted slope.
    """
    slope, intercept = fitted_slope(n_list, errors)
    line = plt.loglog(
        n_list, errors, style, label=f"{name} (slope {slope:.2f})"
    )
    n_fine = np.logspace(np.log10(n_list[0]), np.log10(n_list[-1]), 50)
    plt.loglog(
        n_fine,
        10**intercept * n_fine**slope,
        ":",
        color=line[0].get_color(),
        alpha=0.7,
    )
    return slope
