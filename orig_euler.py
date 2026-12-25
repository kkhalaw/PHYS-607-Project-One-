import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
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
    n_steps = int(round(total_time / dt))
    return np.linspace(0, n_steps * dt, n_steps + 1)


time_range = make_time_range(total_time, dt)


def euler_method(m_init, k1, k2, branching_ratio, total_time, dt):
    time_range = make_time_range(total_time, dt)

    m1 = np.zeros(len(time_range))  # I-131
    m2 = np.zeros(len(time_range))  # Xe-131m
    m3 = np.zeros(len(time_range))  # Xe-131

    m1[0] = m_init  # set initial condition

    for i in range(len(time_range) - 1):
        dM1 = -k1 * m1[i] * dt  # Compute the change in mass by time step(dt)
        dM2m = ((branching_ratio * k1 * m1[i]) - k2 * m2[i]) * dt
        dM3 = (((1 - branching_ratio) * k1 * m1[i]) + k2 * m2[i]) * dt

        # For Xe-131, the change in mass must also incorporate ratio of I-131 that decays into it.

        m1[i + 1] = m1[i] + dM1  # Update the current mass in the storage vector
        m2[i + 1] = m2[i] + dM2m
        m3[i + 1] = m3[i] + dM3

    return time_range, m1, m2, m3


def RK4(m_init, decay1, decay2, branching_ratio, total_time, dt):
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


# Exact (closed-form) solution of the decay chain on any time grid
def exact_solution(t):
    m1 = m_init * np.exp(-decay1 * t)
    m2 = (branching_ratio * decay1 * m_init / (decay2 - decay1)) * (
        np.exp(-decay1 * t) - np.exp(-decay2 * t)
    )
    m3 = m_init - m1 - m2
    return m1, m2, m3


# Comparison of RK4 & Euler to Scipy's solve_ivp
# has to be in a different format to work with solve_ivp :(
def ODES(t, y):
    m1, m2, m3 = y
    dm1 = -decay1 * m1
    dm2 = branching_ratio * decay1 * m1 - decay2 * m2
    dm3 = (1 - branching_ratio) * decay1 * m1 + decay2 * m2
    return [dm1, dm2, dm3]


# SciPy's adaptive RK45 solver, reporting its answer at the times in t_eval.
# Its accuracy is set by rtol/atol, not by dt
def scipy_solution(t_eval):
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


# Comparison of Euler and RK4 methods
time_range_euler, m1_euler, m2_euler, m3_euler = euler_method(
    m_init, decay1, decay2, branching_ratio, total_time, dt
)
time_range_rk4, m1_rk4, m2_rk4, m3_rk4 = RK4(
    m_init, decay1, decay2, branching_ratio, total_time, dt
)

# t_span to end at time_range[-1]
m1_scipy, m2_scipy, m3_scipy = scipy_solution(time_range_euler)

plt.figure(num=1, dpi=150, figsize=(10, 6))
plt.plot(time_range_euler, m1_euler, label="I-131 (Euler)")
plt.plot(time_range_rk4, m1_rk4, "--", label="I-131 (RK4)")
plt.plot(time_range_euler, m1_scipy, ":", lw=2.5, label="I-131 (SciPy)")
plt.plot(time_range_euler, m2_euler, label="Xe-131m (Euler)")
plt.plot(time_range_rk4, m2_rk4, "--", label="Xe-131m (RK4)")
plt.plot(time_range_euler, m2_scipy, ":", lw=2.5, label="Xe-131m (SciPy)")
plt.plot(time_range_euler, m3_euler, label="Xe-131 (Euler)")
plt.plot(time_range_rk4, m3_rk4, "--", label="Xe-131 (RK4)")
plt.plot(time_range_euler, m3_scipy, ":", lw=2.5, label="Xe-131 (SciPy)")
plt.xlabel("Time (days)")
plt.ylabel("Mass (g)")
plt.title("Comparison of Euler, RK4 and SciPy Methods for Decay of I-131")
plt.legend()
plt.grid(True, color="lightgray")
plt.savefig("comparison_euler_vs_rk4.png", bbox_inches="tight")
plt.show()

# They look the same! The difference lies in the accuracy/calculated error
# To quantify the difference, we can compare the Euler and RK4 results with the exact solution.

# Closed form = Mt = M0 * e^-kt
exact_m1, exact_m2, exact_m3 = exact_solution(time_range_euler)


# Error is found by taking the maximum
# absolute difference between
# the numerical solution and the exact solution at each time step.
print(f"Max error (dt = {dt} days)")
print(
    "Max error I-131   Euler:",
    np.max(np.abs(m1_euler - exact_m1)),
    " RK4:",
    np.max(np.abs(m1_rk4 - exact_m1)),
    " SciPy:",
    np.max(np.abs(m1_scipy - exact_m1)),
)
print(
    "Max error Xe-131m Euler:",
    np.max(np.abs(m2_euler - exact_m2)),
    " RK4:",
    np.max(np.abs(m2_rk4 - exact_m2)),
    " SciPy:",
    np.max(np.abs(m2_scipy - exact_m2)),
)
print(
    "Max error Xe-131  Euler:",
    np.max(np.abs(m3_euler - exact_m3)),
    " RK4:",
    np.max(np.abs(m3_rk4 - exact_m3)),
    " SciPy:",
    np.max(np.abs(m3_scipy - exact_m3)),
)


# Is Mass Conserved?
# Compare the total mass at each time step for both Euler and RK4 methods.
total_mass_euler = m1_euler + m2_euler + m3_euler
total_mass_rk4 = m1_rk4 + m2_rk4 + m3_rk4
total_mass_scipy = m1_scipy + m2_scipy + m3_scipy
# Largest departure from the starting mass over the whole run (one number per method)
print("\nLargest deviation of total mass from", m_init, "g:")
print("Total mass Euler:", np.max(np.abs(total_mass_euler - m_init)))
print("Total mass RK4:", np.max(np.abs(total_mass_rk4 - m_init)))
print("Total mass SciPy:", np.max(np.abs(total_mass_scipy - m_init)))


# Truncation error plot
truncation_error_euler = np.max(np.abs(m1_euler - exact_m1))
truncation_error_rk4 = np.max(np.abs(m1_rk4 - exact_m1))
truncation_error_scipy = np.max(np.abs(m1_scipy - exact_m1))
print(
    "\nTruncation error I-131   Euler:",
    truncation_error_euler,
    " RK4:",
    truncation_error_rk4,
    " Scipy:",
    truncation_error_scipy,
)

# Error against time at dt = 0.01. A log y-axis with a linear time axis keeps
# the t = 0 point (where every error is zero) from breaking a log x-axis
plt.figure(num=2, dpi=150, figsize=(7, 5))
plt.semilogy(time_range_euler[1:], np.abs(m1_euler - exact_m1)[1:], label="Euler Error")
plt.semilogy(time_range_euler[1:], np.abs(m1_rk4 - exact_m1)[1:], label="RK4 Error")
plt.semilogy(time_range_euler[1:], np.abs(m1_scipy - exact_m1)[1:], label="Scipy Error")
plt.xlabel("Time (days)")
plt.ylabel("Absolute error in I-131 mass (g)")
plt.title(f"Error Against Time for I-131 (dt = {dt} days)")
plt.legend()
plt.grid(True, color="lightgray")
plt.savefig("truncation_error_plot.png", bbox_inches="tight")
plt.show()


# Truncation error scaling: max error over the whole run against step size.
# Euler should follow error ∝ dt (slope 1) and RK4 error ∝ dt^4 (slope 4)
dt_values = np.array([1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001])
max_err_euler = []
max_err_rk4 = []
max_err_scipy = []
for step in dt_values:
    t_e, m1_e, _, _ = euler_method(
        m_init, decay1, decay2, branching_ratio, total_time, step
    )
    t_r, m1_r, _, _ = RK4(m_init, decay1, decay2, branching_ratio, total_time, step)
    m1_exact_step = exact_solution(t_e)[0]
    m1_s = scipy_solution(t_e)[0]
    max_err_euler.append(np.max(np.abs(m1_e - m1_exact_step)))
    max_err_rk4.append(np.max(np.abs(m1_r - m1_exact_step)))
    max_err_scipy.append(np.max(np.abs(m1_s - m1_exact_step)))
max_err_euler = np.array(max_err_euler)
max_err_rk4 = np.array(max_err_rk4)
max_err_scipy = np.array(max_err_scipy)

print("\nMax error in I-131 against step size:")
print(f"  {'dt (days)':>9s} {'Euler':>12s} {'RK4':>12s} {'SciPy':>12s}")
for step, e_e, e_r, e_s in zip(dt_values, max_err_euler, max_err_rk4, max_err_scipy):
    print(f"  {step:9.3f} {e_e:12.3e} {e_r:12.3e} {e_s:12.3e}")

# Fitted slopes. RK4 reaches floating-point roundoff (~1e-12) for small dt,
# so only the points above that floor are used in its fit
slope_euler = np.polyfit(np.log10(dt_values), np.log10(max_err_euler), 1)[0]
rk4_fit = max_err_rk4 > 1e-11
slope_rk4 = np.polyfit(np.log10(dt_values[rk4_fit]), np.log10(max_err_rk4[rk4_fit]), 1)[
    0
]
print(f"  Fitted slope Euler: {slope_euler:.3f} (expected 1)")
print(
    f"  Fitted slope RK4:   {slope_rk4:.3f} (expected 4, fit over dt >= {dt_values[rk4_fit].min()})"
)

plt.figure(num=3, dpi=150, figsize=(7, 5))
plt.loglog(
    dt_values, max_err_euler, "o-", label=f"Euler (fitted slope {slope_euler:.2f})"
)
plt.loglog(dt_values, max_err_rk4, "s-", label=f"RK4 (fitted slope {slope_rk4:.2f})")
plt.loglog(dt_values, max_err_scipy, "x--", label="SciPy RK45 (rtol = 1e-10)")
# Reference lines of slope 1 and 4, anchored to the largest-dt point of each method
plt.loglog(
    dt_values,
    max_err_euler[0] * (dt_values / dt_values[0]) ** 1,
    "k:",
    label="Reference slope 1",
)
plt.loglog(
    dt_values,
    max_err_rk4[0] * (dt_values / dt_values[0]) ** 4,
    "k-.",
    label="Reference slope 4",
)
plt.xlabel("Time step dt (days)")
plt.ylabel("Max absolute error in I-131 mass (g)")
plt.title("Truncation Error Scaling: Max Error vs Step Size")
plt.ylim(1e-14, 1e2)
plt.legend(fontsize=8)
plt.grid(True, which="both", color="lightgray")
plt.savefig("error_vs_dt_plot.png", bbox_inches="tight")
plt.show()


# Euler with large step size: goes to shit

time_range_euler_large, m1_euler_large, m2_euler_large, m3_euler_large = euler_method(
    m_init, decay1, decay2, branching_ratio, total_time, 0.1
)
# RK4 at the same large step, and the exact solution on that coarser grid
time_range_rk4_large, m1_rk4_large, m2_rk4_large, m3_rk4_large = RK4(
    m_init, decay1, decay2, branching_ratio, total_time, 0.1
)
exact_m1_large, exact_m2_large, exact_m3_large = exact_solution(time_range_euler_large)
print("\nLarge step (dt = 0.1 days)")
print(
    "Max error I-131   Euler (large step):",
    np.max(np.abs(m1_euler_large - exact_m1_large)),
    " RK4:",
    np.max(np.abs(m1_rk4_large - exact_m1_large)),
)
print(
    "Max error Xe-131m   Euler (large step):",
    np.max(np.abs(m2_euler_large - exact_m2_large)),
    " RK4:",
    np.max(np.abs(m2_rk4_large - exact_m2_large)),
)
print(
    "Max error Xe-131   Euler (large step):",
    np.max(np.abs(m3_euler_large - exact_m3_large)),
    " RK4:",
    np.max(np.abs(m3_rk4_large - exact_m3_large)),
)


# Stability check: each Euler step multiplies the I-131 mass by (1 - k*dt).
# Once dt > 2/k (about 23 days) that factor is below -1, so the mass flips sign
# and grows every step instead of decaying
print(f"\nEuler stability limit: dt < 2/k = {2 / decay1:.2f} days")
for big_step in [10, 25]:
    _, m1_big, _, _ = euler_method(
        m_init, decay1, decay2, branching_ratio, total_time, big_step
    )
    print(f"  dt = {big_step} days, I-131 mass at each step:", np.round(m1_big[:5], 2))
