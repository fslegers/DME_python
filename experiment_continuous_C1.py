from AlleePopulationClassCP import AlleePopulationCP
import numpy as np

"""
Experiment C1
Smooth changes in carrying capacity Kc
"""

# Build an experiment whose starting point is the equilibrium of old_params.
old_params = {'r': 0.12, 'T': 5, 'Kc': 50, 'm': 0.55, 'phi1': 0.0001, 'phi2': 0.00001, 'S': 50}
new_params = {'r': 0.24, 'T': 10, 'Kc': 150, 'm': 1, 'phi1': 0.0001, 'phi2': 0.000005, 'S': 50}

o = AlleePopulationCP(old_params,
                      new_params,
                      1.0,
                      perturbation_rate=1,
                      kc_amplitude=100,
                      time_points=[])

# Slow:     perturbation_rate=1, amplitude=75
# Medium:   perturbation_rate=2, amplitude=75
# Fast:     perturbation_rate=5, amplitude=75
# DME Failure: perturbation_rate=2*np.pi/0.001, kc_amplitude=75

# Run direct simulations and DME
dt = 0.01
T = 10

print("Starting stochastic simulations.....")
o.runStochasticSimulations(dt = dt, t = T)

print("Starting DME.....")
o.runDME(nt = int(T/dt),
         t = T,
         rcond=1e-06,
         null_rate=10)

# Plot results
fig_moments = o.plot_moments()
fig_moments.show()

fig_forces = o.plot_forces()
fig_forces.show()

# fig_distr = o.plot_distributions()
# fig_distr.show()