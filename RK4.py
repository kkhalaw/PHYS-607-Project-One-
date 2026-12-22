##For the full 4th Order Runge-Kutta method, we take the average of four vector directions, 
# then take a delta-t Forward Euler's step in that average direction.

import numpy as np
from matplotlib import pyplot as plt
from scipy.integrate import solve_ivp


def RK4_method(m_init, decay1, decay2, branching_ratio, total_time, dt):
    # take an average of the 4 vector directions,
    # take a delta t Euler step in that direction
    # xk+1 = xk + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)

    time_range = np.arange(0, total_time, dt)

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
            m1[i] + 0.5 * dt * k1_m1, m2[i] + 0.5 * dt * k1_m2, m3[i] + 0.5 * dt * k1_m3
        )  # f: f2
        k3_m1, k3_m2, k3_m3 = f(
            m1[i] + 0.5 * dt * k2_m1, m2[i] + 0.5 * dt * k2_m2, m3[i] + 0.5 * dt * k2_m3
        )  # f: f3
        k4_m1, k4_m2, k4_m3 = f(
            m1[i] + dt * k3_m1, m2[i] + dt * k3_m2, m3[i] + dt * k3_m3
        )  # f: f4

        # update corresponding masses
        m1[i + 1] = m1[i] + (dt / 6.0) * (k1_m1 + 2 * k2_m1 + 2 * k3_m1 + k4_m1)
        m2[i + 1] = m2[i] + (dt / 6.0) * (k1_m2 + 2 * k2_m2 + 2 * k3_m2 + k4_m2)
        m3[i + 1] = m3[i] + (dt / 6.0) * (k1_m3 + 2 * k2_m3 + 2 * k3_m3 + k4_m3)

    return time_range, m1, m2, m3
