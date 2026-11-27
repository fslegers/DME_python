from AlleePopulationClass import AlleePopulation
from plotting_update_components import plot_update_components

import numpy as np
import matplotlib.pyplot as plt

"""
Experiment B
Density-dependence: switching on, then off again
"""

# Build an experiment whose starting point is the equilibrium of old_params.
off_params = {'r': 0.12, 'T': 5, 'Kc': 50, 'm': 1, 'phi1': 0.0, 'phi2': 0.0, 'S': 50}
on_params = {'r': 0.24, 'T': 10, 'Kc': 100, 'm': 1, 'phi1': 0.0001, 'phi2': 0.00005, 'S': 50}

nt = 1000
T = 10

m1 = AlleePopulation(off_params, on_params, 1.0, time_points=[0.01, 0.1, 10])
m2 = AlleePopulation(on_params, off_params, 1.0, time_points=[0.01, 0.1, 10])

print("Turning on density-dependence")
print("     Starting stochastic simulations.....")
m1.runStochasticSimulations(dt = 0.001, t = T)

print("     Starting DME.....")
m1.runDME(nt = nt, t = T, rcond=1e-06, null_rate=50)

# Plot results
fig_moments = m2.plot_moments()
fig_moments.show()

fig_forces = m2.plot_forces()
fig_forces.show()

fig_distr = m2.plot_distributions()
fig_distr.show()

fig, axs, results, direction_times = plot_update_components(m2, T, nt)

del(m1)

print("Turning off density-dependence")
m2.old_params = on_params
m2.new_params = off_params

print("     Starting stochastic simulations.....")
m2.runStochasticSimulations(dt = 0.001, t = T)

print("     Starting DME.....")
m2.runDME(nt = nt, t = T, rcond=1e-06, null_rate=50)

# Plot results
fig_moments = m2.plot_moments()
fig_moments.show()

fig_forces = m2.plot_forces()
fig_forces.show()

fig_distr = m2.plot_distributions()
fig_distr.show()

fig, axs, results, direction_times = plot_update_components(m2, T, nt)