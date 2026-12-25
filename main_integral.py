"""Main script for the definite-integral problem: integrating I-131 decay.

Integrates m(t) = m0 * exp(-k t) with left Riemann, trapezoidal and
Simpson's rules (hand-written and SciPy), compares each with the exact
integral, measures convergence rates, and runs physical checks (linearity
in m0 and the long-time limit m0/k).

Run with:  python main_integral.py
Figures are saved as PNG files in the current directory and also shown.
"""

import math
import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate

from decay_model import Initial_M, t_half, mass, analytical_integral
from integration_methods import (
    left_riemann_sum,
    trapezoidal_sum,
    simpson_sum,
    scipy_trap,
    scipy_simp,
)
from convergence import plot_with_fit

# Comparison to similar implementations in scipy


print(
    "Scipy Trapezoidal Sum:",
    scipy.integrate.trapezoid(
        [mass(t, Initial_M, t_half) for t in np.linspace(0, 30, 1001)],
        np.linspace(0, 30, 1001),
    ),
)

print(
    "Scipy Simpson Sum:",
    scipy.integrate.simpson(
        [mass(t, Initial_M, t_half) for t in np.linspace(0, 30, 1001)],
        np.linspace(0, 30, 1001),
    ),
)


print("Left Riemann Sum:", left_riemann_sum(0, 30, 1000, Initial_M, t_half))

print("Trapezoidal Sum:", trapezoidal_sum(0, 30, 1000, Initial_M, t_half))

print("Simpson Sum:", simpson_sum(0, 30, 1000, Initial_M, t_half))

print("Analytical Integral:", analytical_integral(0, 30, Initial_M, t_half))


# Result plot:
# Plot the cumulative integral from 0 to t against t, with the analytical
# solution, each of your methods and SciPy's on the same axes.

# A deliberately coarse n so the differences between methods are visible;
# at n = 1000 every curve sits on top of the exact one
n_plot = 10  # must be even for Simpson's rule
t_values = np.linspace(0.5, 30, 60)

cumulative = {
    "Left Riemann": [left_riemann_sum(0, t, n_plot) for t in t_values],
    "Trapezoidal": [trapezoidal_sum(0, t, n_plot) for t in t_values],
    "Simpson": [simpson_sum(0, t, n_plot) for t in t_values],
    "Trapezoidal (SciPy)": [scipy_trap(0, t, n_plot) for t in t_values],
    "Simpson's (SciPy)": [scipy_simp(0, t, n_plot) for t in t_values],
}
exact_cumulative = analytical_integral(0, t_values)

fig, (ax_top, ax_bottom) = plt.subplots(
    2, 1, num=1, dpi=150, figsize=(7, 8), sharex=True
)

# Top panel: the cumulative integrals themselves
ax_top.plot(t_values, exact_cumulative, "k-", lw=2.5, label="Analytical")
markers = ["o", "s", "^", "x", "+"]
for (name, values), marker in zip(cumulative.items(), markers):
    ax_top.plot(t_values, values, marker, ms=4, ls="none", label=name)
ax_top.set_ylabel("Cumulative integral (mass × days)")
ax_top.set_title(f"Cumulative integral from 0 to t (n = {n_plot} intervals)")
ax_top.legend()
ax_top.grid(True, color="lightgray")

# Bottom panel: absolute error of each method against the exact solution
for (name, values), marker in zip(cumulative.items(), markers):
    error = np.abs(np.array(values) - exact_cumulative)
    ax_bottom.semilogy(t_values, error, marker + "-", ms=3, label=name)
ax_bottom.set_xlabel("Upper limit t (days)")
ax_bottom.set_ylabel("Absolute error")
ax_bottom.legend(fontsize=8)
ax_bottom.grid(True, color="lightgray")
plt.savefig("cumulative_integral_plot.png", bbox_inches="tight")
plt.show()


# Convergence Plot
n_values = [10, 50, 100, 500, 1000]
left_riemann_errors = [
    abs(
        left_riemann_sum(0, 30, n, Initial_M, t_half)
        - analytical_integral(0, 30, Initial_M, t_half)
    )
    for n in n_values
]
trapezoidal_errors = [
    abs(
        trapezoidal_sum(0, 30, n, Initial_M, t_half)
        - analytical_integral(0, 30, Initial_M, t_half)
    )
    for n in n_values
]
simpson_errors = [
    abs(
        simpson_sum(0, 30, n, Initial_M, t_half)
        - analytical_integral(0, 30, Initial_M, t_half)
    )
    for n in n_values
]


plt.figure(num=2, dpi=150, figsize=(7, 5))
slope_left = plot_with_fit(
    n_values, left_riemann_errors, "o-", "Left Riemann Error"
)
slope_trap = plot_with_fit(
    n_values, trapezoidal_errors, "o-", "Trapezoidal Error"
)
slope_simp = plot_with_fit(n_values, simpson_errors, "o-", "Simpson Error")
plt.xlabel("Number of intervals (n)")
plt.ylabel("Error")
plt.title("Convergence of Numerical Integration Methods")
plt.legend()
plt.grid(True, color="lightgray")
plt.savefig("convergence_plot.png", bbox_inches="tight")
plt.show()

print("\nFitted convergence slopes (error ∝ n^slope):")
print(f"  Left Riemann: {slope_left:.3f}  (expected -1)")
print(f"  Trapezoidal:  {slope_trap:.3f}  (expected -2)")
print(f"  Simpson:      {slope_simp:.3f}  (expected -4)")


# Convergence plot including SciPy methods
# (the error lists for the hand-written methods are reused from above)

scipy_trap_errors = [
    abs(scipy_trap(0, 30, n) - analytical_integral(0, 30, Initial_M, t_half))
    for n in n_values
]
scipy_simp_errors = [
    abs(scipy_simp(0, 30, n) - analytical_integral(0, 30, Initial_M, t_half))
    for n in n_values
]


plt.figure(num=3, dpi=150, figsize=(7, 5))
plot_with_fit(n_values, left_riemann_errors, "o-", "Left Riemann Error")
plot_with_fit(n_values, trapezoidal_errors, "o-", "Trapezoidal Error")
plot_with_fit(n_values, simpson_errors, "o-", "Simpson Error")
plot_with_fit(n_values, scipy_trap_errors, "x--", "Trapezoidal (SciPy)")
plot_with_fit(n_values, scipy_simp_errors, "x--", "Simpson's (SciPy)")

plt.xlabel("Number of intervals (n)")
plt.ylabel("Absolute error")
plt.title("Convergence of Integration Methods with SciPy")
plt.legend(fontsize=8)
plt.grid(True, color="lightgray")
plt.savefig("convergence_plot_scipy.png", bbox_inches="tight")
plt.show()


# Physical properties tests:

# Test 1: linearity in m0. The integral is proportional to m0, so doubling the
# initial mass must double the integral for every method, not just
# approximately
print("\nTest 1: linearity in m0 (ratio I(2·m0) / I(m0) should be 2)")
methods = {
    "Left Riemann": lambda m0: left_riemann_sum(0, 30, 1000, m0),
    "Trapezoidal": lambda m0: trapezoidal_sum(0, 30, 1000, m0),
    "Simpson": lambda m0: simpson_sum(0, 30, 1000, m0),
    "Trapezoidal (SciPy)": lambda m0: scipy_trap(0, 30, 1000, m0),
    "Simpson's (SciPy)": lambda m0: scipy_simp(0, 30, 1000, m0),
    "Analytical": lambda m0: analytical_integral(0, 30, m0),
}
for name, method in methods.items():
    ratio = method(2 * Initial_M) / method(Initial_M)
    # rtol of 1e-12 allows only floating-point rounding, not a real deviation
    passed = np.isclose(ratio, 2.0, rtol=1e-12, atol=0)
    print(f"  {name:20s} ratio = {ratio:.15f}  {'PASS' if passed else 'FAIL'}")
    assert passed, f"{name} is not linear in m0"

# As b → ∞, the integral should approach m₀/k = m₀·t½/ln 2, which is about
# 2325.6 for your parameters.

k = math.log(2) / t_half
limit = Initial_M / k  # m0 / k = m0 · t½ / ln 2
print(f"\nTest 2: long-time limit, m0/k = {limit:.6f}")
print(
    f"  {'half-lives':>10s} {'b (days)':>9s} {'Simpson':>14s} "
    f"{'Analytical':>14s} {'m0/k - I':>12s} {'% of limit':>11s}"
)

half_life_counts = np.arange(1, 21)  # integrate out to 20 half-lives
simpson_long = []
analytical_long = []
for N in half_life_counts:
    b = N * t_half
    # Keep the step size fixed (100 intervals per half-life) so accuracy
    # does not drop as the interval grows
    n = 100 * int(N)
    simpson_long.append(simpson_sum(0, b, n))
    analytical_long.append(analytical_integral(0, b))
    print(
        f"  {N:10d} {b:9.2f} {simpson_long[-1]:14.6f} "
        f"{analytical_long[-1]:14.6f} "
        f"{limit - analytical_long[-1]:12.6f} "
        f"{100 * analytical_long[-1] / limit:10.5f}%"
    )

# The exact gap is m0/k · 2^(-N): it halves with every extra half-life
expected_gap = limit * 2.0 ** (-half_life_counts)
assert np.allclose(limit - np.array(analytical_long), expected_gap, rtol=1e-9)
assert abs(simpson_long[-1] - limit) / limit < 1e-5, "Did not converge to m0/k"
print("  PASS: integral converges to m0/k; gap halves every half-life")

fig, (ax_left, ax_right) = plt.subplots(
    1, 2, num=4, dpi=150, figsize=(11, 4.5)
)

# Left panel: the integral approaching its asymptote
ax_left.plot(half_life_counts, simpson_long, "o-", label="Simpson (numerical)")
ax_left.plot(half_life_counts, analytical_long, "k--", label="Analytical")
ax_left.axhline(limit, color="red", ls=":", label=f"m0/k = {limit:.1f}")
ax_left.set_xlabel("Upper limit b (number of half-lives)")
ax_left.set_ylabel("Integral from 0 to b (mass × days)")
ax_left.set_title("Integral approaching the long-time limit")
ax_left.legend()
ax_left.grid(True, color="lightgray")

# Right panel: the remaining gap on a log scale is a straight line,
# showing it shrinks by a factor of 2 for every half-life
ax_right.semilogy(
    half_life_counts,
    limit - np.array(simpson_long),
    "o",
    label="m0/k − Simpson",
)
ax_right.semilogy(half_life_counts, expected_gap, "k--", label="(m0/k)·2^(−N)")
ax_right.set_xlabel("Upper limit b (number of half-lives)")
ax_right.set_ylabel("Remaining gap to m0/k")
ax_right.set_title("Gap halves with each half-life")
ax_right.legend()
ax_right.grid(True, color="lightgray")
plt.tight_layout()
plt.savefig("long_time_limit_plot.png", bbox_inches="tight")
plt.show()


# Predicted vs measured truncation error
delta_m = Initial_M - mass(30)
print("\nMeasured vs predicted global truncation error:")
print(
    f"  {'n':>5s} {'Riemann':>10s} {'predicted':>10s} "
    f"{'Trapezoid':>11s} {'predicted':>11s} "
    f"{'Simpson':>11s} {'predicted':>11s}"
)
exact_30 = analytical_integral(0, 30)
for n in n_values:
    h = 30 / n
    print(
        f"  {n:5d} {abs(left_riemann_sum(0, 30, n) - exact_30):10.4g} "
        f"{h / 2 * delta_m:10.4g} "
        f"{abs(trapezoidal_sum(0, 30, n) - exact_30):11.4g} "
        f"{k * h**2 / 12 * delta_m:11.4g} "
        f"{abs(simpson_sum(0, 30, n) - exact_30):11.4g} "
        f"{k**3 * h**4 / 180 * delta_m:11.4g}"
    )


# Simpson's rule with an odd number of intervals
print("\nSimpson's rule with odd n (absolute error):")
print(
    f"  {'n':>5s} {'simpson_sum':>12s} {'SciPy simpson':>14s} "
    f"{'trapezoidal':>12s}"
)
for n in [9, 11, 51, 101, 999]:
    print(
        f"  {n:5d} {abs(simpson_sum(0, 30, n) - exact_30):12.3e} "
        f"{abs(scipy_simp(0, 30, n) - exact_30):14.3e} "
        f"{abs(trapezoidal_sum(0, 30, n) - exact_30):12.3e}"
    )
