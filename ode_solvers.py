"""Hand-written fixed-step ODE solvers (Euler and RK4) for the I-131 chain.

The system solved is

    dM1/dt = -k1 * M1                               (I-131)
    dM2/dt = b * k1 * M1 - k2 * M2                  (Xe-131m)
    dM3/dt = (1 - b) * k1 * M1 + k2 * M2            (Xe-131)

where b is the branching ratio into the metastable state.
"""

import numpy as np

from ode_params import make_time_range


def euler_method(m_init, k1, k2, branching_ratio, total_time, dt):
    """Integrate the decay chain with the forward Euler method.

    Parameters
    ----------
    m_init : float
        Initial mass of I-131 in grams (Xe-131m and Xe-131 start at 0).
    k1 : float
        Decay constant of I-131, per day.
    k2 : float
        Decay constant of Xe-131m, per day.
    branching_ratio : float
        Fraction of I-131 decays that produce Xe-131m.
    total_time : float
        Length of the run, in days.
    dt : float
        Time step, in days.

    Returns
    -------
    tuple of numpy.ndarray
        (time_range, m1, m2, m3): times and masses of I-131, Xe-131m and
        Xe-131 at each time.
    """
    time_range = make_time_range(total_time, dt)

    m1 = np.zeros(len(time_range))  # I-131
    m2 = np.zeros(len(time_range))  # Xe-131m
    m3 = np.zeros(len(time_range))  # Xe-131

    m1[0] = m_init  # set initial condition

    for i in range(len(time_range) - 1):
        dM1 = -k1 * m1[i] * dt  # Compute the change in mass by time step(dt)
        dM2m = ((branching_ratio * k1 * m1[i]) - k2 * m2[i]) * dt
        dM3 = (((1 - branching_ratio) * k1 * m1[i]) + k2 * m2[i]) * dt

        # For Xe-131, the change in mass must also incorporate ratio of I-131
        # that decays into it.

        m1[i + 1] = (
            m1[i] + dM1
        )  # Update the current mass in the storage vector
        m2[i + 1] = m2[i] + dM2m
        m3[i + 1] = m3[i] + dM3

    return time_range, m1, m2, m3


def RK4(m_init, decay1, decay2, branching_ratio, total_time, dt):
    """Integrate the decay chain with the classical 4th-order Runge-Kutta.

    Parameters
    ----------
    m_init : float
        Initial mass of I-131 in grams (Xe-131m and Xe-131 start at 0).
    decay1 : float
        Decay constant of I-131, per day.
    decay2 : float
        Decay constant of Xe-131m, per day.
    branching_ratio : float
        Fraction of I-131 decays that produce Xe-131m.
    total_time : float
        Length of the run, in days.
    dt : float
        Time step, in days.

    Returns
    -------
    tuple of numpy.ndarray
        (time_range, m1, m2, m3): times and masses of I-131, Xe-131m and
        Xe-131 at each time.
    """
    # take an average of the 4 vector directions,
    # take a delta t Euler step in that direction
    # xk+1 = xk + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)

    time_range = make_time_range(total_time, dt)

    # storage vectors yayy
    m1 = np.zeros(len(time_range))  # I-131
    m2 = np.zeros(len(time_range))  # Xe-131m
    m3 = np.zeros(len(time_range))  # Xe-131

    m1[0] = m_init  # set initial condition

    # calculate the derivatives of the system of ODEs
    def f(m1, m2, m3):
        dM1 = -decay1 * m1
        dM2m = (branching_ratio * decay1 * m1) - decay2 * m2
        dM3 = ((1 - branching_ratio) * decay1 * m1) + decay2 * m2
        return dM1, dM2m, dM3

    for i in range(len(time_range) - 1):
        k1_m1, k1_m2, k1_m3 = f(m1[i], m2[i], m3[i])  # f1

        k2_m1, k2_m2, k2_m3 = f(
            m1[i] + 0.5 * dt * k1_m1,
            m2[i] + 0.5 * dt * k1_m2,
            m3[i] + 0.5 * dt * k1_m3,
        )  # f: f2
        k3_m1, k3_m2, k3_m3 = f(
            m1[i] + 0.5 * dt * k2_m1,
            m2[i] + 0.5 * dt * k2_m2,
            m3[i] + 0.5 * dt * k2_m3,
        )  # f: f3
        k4_m1, k4_m2, k4_m3 = f(
            m1[i] + dt * k3_m1, m2[i] + dt * k3_m2, m3[i] + dt * k3_m3
        )  # f: f4

        # update corresponding masses
        m1[i + 1] = m1[i] + (dt / 6.0) * (
            k1_m1 + 2 * k2_m1 + 2 * k3_m1 + k4_m1
        )
        m2[i + 1] = m2[i] + (dt / 6.0) * (
            k1_m2 + 2 * k2_m2 + 2 * k3_m2 + k4_m2
        )
        m3[i + 1] = m3[i] + (dt / 6.0) * (
            k1_m3 + 2 * k2_m3 + 2 * k3_m3 + k4_m3
        )

    return time_range, m1, m2, m3
