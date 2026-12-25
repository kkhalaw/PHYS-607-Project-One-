"""Physical constants, numerical settings and time grid for the I-131 chain.

I-131 decays into both Xe-131 (~99%) and Xe-131m (metastable, 1%).
The sample is assumed to start as pure I-131.
"""

import numpy as np
import math

# I-131 decays into both Xe-131 (~99%) and Xe-131m (metastable, 1%)
# Assume the sample is pure I-131

m_init = 200  # initial amount of Iodine 131 in grams
decay1 = (math.log(2)) / 8.06  # decay rate per day for I-131
decay2 = (math.log(2)) / 11.9  # decay rate per day for Xe-131m
branching_ratio = 0.01
total_time = 100  # Total time to run integration in units of days
dt = 0.01  # time step in days


# Time grid from 0 to total_time inclusive. np.arange leaves out the endpoint
# (it stopped at 99.99 days), so linspace with a whole number of steps is used
def make_time_range(total_time, dt):
    """Return an evenly spaced time grid from 0 to total_time inclusive.

    Parameters
    ----------
    total_time : float
        End time of the grid, in days.
    dt : float
        Time step, in days.

    Returns
    -------
    numpy.ndarray
        Array of n_steps + 1 times, where n_steps = round(total_time / dt).
    """
    n_steps = int(round(total_time / dt))
    return np.linspace(0, n_steps * dt, n_steps + 1)


time_range = make_time_range(total_time, dt)
