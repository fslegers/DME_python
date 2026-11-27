from AlleePopulationClassCP2 import AlleePopulationCP

import numpy as np
import matplotlib.pyplot as plt

"""
Experiment C2
Smooth changes in phi1 and phi2
"""

# Build an experiment whose starting point is the equilibrium of old_params.
r = 0.24
T = 5
K = 100
phi1 = 0.00005
phi2 = 0.00001

params = {'r': r, 'T': T, 'Kc': K, 'm': 1, 'phi1': phi1, 'phi2': phi2, 'S': 50}

m = AlleePopulationCP(params,
                      params,
                      1.0,
                      perturbation_rate_1=1,
                      perturbation_rate_2=1.5,
                      amplitude_1=phi1,
                      amplitude_2=phi2,
                      time_points=[1.8, 2.2, 4])

# Run direct simulations and DME
print("Starting stochastic simulations.....")
m.runStochasticSimulations(dt = 0.001, t = 10)

print("Starting DME.....")
m.runDME(nt = 100,
         t = 10,
         rcond=1e-06,
         null_rate=50)

# Plot results
fig_moments = m.plot_moments()
fig_moments.show()

fig_forces = m.plot_forces()
fig_forces.show()

fig_distr = m.plot_distributions()
fig_distr.show()