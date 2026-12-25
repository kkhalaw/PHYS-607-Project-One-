# KK-PHYS-607-Project-One
# I-131 Radioactive Decay Problem

This project has two parts:

1. **ODE problem.** Solves the decay chain I-131 → Xe-131m (1%) / Xe-131 (99%) with Forward Euler, RK4 and SciPy's `solve_ivp`. Compares each result with the exact solution, then checks mass conservation, error scaling with step size, and Forward Euler's stability limit.
2. **Definite integral problem.** Integrates the I-131 decay curve with left Riemann, trapezoidal and Simpson's rules, both hand-written and SciPy's. It compares each result with the exact integral and checks convergence rates and physical properties: linearity in m0 and the long-time limit m0/k.

## Requirements

- numpy
- scipy 
- matplotlib


## Usage

Run these two commands from inside this folder:

```
python main_ode.py         # ODE problem
python main_integral.py    # definite integral problem
```

Each script prints its results to the terminal and saves its figures as PNG files in the current folder. It also opens each figure in a window. 


### Output

`main_ode.py` prints the maximum errors against the exact solution, mass conservation, the error-vs-step-size table with fitted slopes, large-step results and the stability demonstration. It saves these figures:

- `comparison_euler_vs_rk4.png`
- `truncation_error_plot.png`
- `error_vs_dt_plot.png`

`main_integral.py` prints the integral values from each method, the fitted convergence slopes, the linearity and long-time-limit tests (these are `assert` checks), the predicted vs measured truncation error, and Simpson's rule with odd n. It saves these figures:

- `cumulative_integral_plot.png`
- `convergence_plot.png`
- `convergence_plot_scipy.png`
- `long_time_limit_plot.png`

## File layout

| File | Contents |
|---|---|
| `ode_params.py` | Constants (initial mass, decay rates, branching ratio, run length, dt) and `make_time_range` |
| `ode_solvers.py` | `euler_method` and `RK4` |
| `ode_reference.py` | `exact_solution`, `ODES` and `scipy_solution` (SciPy RK45) |
| `main_ode.py` | Produces every ODE result and figure |
| `decay_model.py` | `Initial_M`, `t_half`, `mass(t)` and `analytical_integral` |
| `integration_methods.py` | `left_riemann_sum`, `trapezoidal_sum`, `simpson_sum`, `scipy_trap` and `scipy_simp` |
| `convergence.py` | `fitted_slope` and `plot_with_fit`, the log-log convergence helpers |
| `main_integral.py` | Produces every integration result and figure |
