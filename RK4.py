##For the full 4th Order Runge-Kutta method, we take the average of four vector directions, 
# then take a delta-t Forward Euler's step in that average direction.

import numpy as np
from matplotlib import pyplot as plt
from scipy.integrate import solve_ivp


k1 = f(xk, tk) #at time k. vector field at base point

k2 = f(xk + (dt/2) * k1, tk + (dt/2)) #evaluate the vector fieled after half Euler's step in the direction of k1

k3 = f(xk + (dt/2) * k2, tk + (dt/2)) #evaluate the vector field after half Euler's step in the direction of k2

k4 = f(xk + dt * k3, tk + dt) #evaluate the vector field after a Full Euler's step in the f3 direction. 


xk+1 = xk + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)

def rk4singlestep(fun, dt, t0, y0):
    f1 = fun(t0, y0)
    f2 = fun(t0 + dt / 2, y0 + (dt / 2) * f1)
    f3 = fun(t0 + dt / 2, y0 + (dt / 2) * f2)
    f4 = fun(t0 + dt, y0 + dt * f3)
    yout = y0 + (dt / 6) * (f1 + 2 * f2 + 2 * f3 + f4)

    return yout


# This function does a single 4th-order Runge-Kutta step for ODE integration,
# where fun is the ODE, dt is the timestep, t0 is the current time, and y0 is the current initial condition/point.