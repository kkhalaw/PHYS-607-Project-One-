import numpy as np
import matplotlib.pyplot as plt
import math


#I-131 decays into both Xe-131 (~99.87%) and Xe-131m (metastable, 1%)

m_init = 200 #initial amount of Iodine 131 in grams
k1 = (math.log(2))/8 #decay rate per day for I-131
k2 = (math.log(2))/ 11.9 # decay rate per day for Xe-131m
branching_ratio = 0.01
total_time = 100 #Total time to run integration in units of days
dt = 0.01 #time step in days

time_range = np.arange(0,total_time, dt)

#create a storage vector for:
m1 = np.zeros(len(time_range)) #I-131
m2 = np.zeros(len(time_range)) #Xe-131m
m3 = np.zeros(len(time_range)) #Xe-131

m1[0] = m_init  #set initial condition

for i in range(len(time_range)- 1):
    dM1 = -k1 * m1[i] * dt # Compute the change in mass by time step(dt)
    dM2m = ((branching_ratio * k1 * m1[i]) - k2 * m2[i]) * dt              
    dM3 = (((1 - branching_ratio) * k1 * m1[i])+ k2 * m2 [i]) * dt

     #For Xe-131, the change in mass must also incorporate ratio of I-131 that decays into it.

    m1[i + 1] = m1[i] + dM1 #Update the current mass in the storage vector 
    m2[i + 1] = m2[i] + dM2m
    m3[i + 1] = m3[i] + dM3 

print(np.max(np.abs(m1 +m2 + m3 - m_init))) #Should print a very small number to show mass is mostly conserved