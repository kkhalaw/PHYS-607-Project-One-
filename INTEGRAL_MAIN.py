import math
import matplotlib.pyplot as plt
import numpy as np
import RIEMANN_SUM



#Derive an equation to calculate how much mass of a sample is left after a certain amount of time has elapsed 

# Equation representing mass of a sample as a function of time:
#-dN/dt = K * Nt

#Once integrated, it becomes:
# Nt = No * e^-k * t

# Nt is mass at time = t
# No is initial conditions of sample
#e * rate constant * time


#VALIDATION: How can we verify that the derived equation correctly predicts the mass of a sample over time? 
#How does the simulation run for extended periods of time
