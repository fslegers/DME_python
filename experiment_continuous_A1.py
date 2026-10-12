import numpy as np
from matplotlib import pyplot as plt

from AlleePopulationClassContinuousPerturbation import AlleePopulationCP

"""
Experiment A.1:
"""

# Build an experiment whose starting point is the equilibrium of old_params.
old_params = {'r': 0.12, 'T': 3, 'Kc': 800, 'm': 10, 'phi1': 0, 'phi2': 0, 'S': 100}
new_params = {'r': 0.12, 'T': 3, 'Kc': 800, 'm': 10, 'phi1': 0, 'phi2': 0, 'S': 100}

m = AlleePopulationCP(old_params,
                      new_params,
                      1.0,
                      perturbation_rate=1,
                      kc_amplitude=10,
                      time_points=[0.001, 0.2, 0.5])   # Als je de distributies wilt zien op bepaalde tijdstippen, moet je hier een lijst van tijdstippen invullen

# Slow:     perturbation_rate=1, amplitude=10
# Medium:   perturbation_rate=2, amplitude=50
# Fast:     perturbation_rate=3, amplitude=100

print("Starting stochastic simulations.....")
m.runStochasticSimulations(dt = 0.001, t = 15)

print("Starting DME.....")
m.runDME(nt = 1000,
         t = 15,
         rcond=1e-06,
         null_rate=1e03) #1e03

# Plot results
fig_moments = m.plot_moments()
fig_moments.show()

fig_forces = m.plot_forces()
fig_forces.show()

# fig_distr = m.plot_distributions()
# fig_distr.show()

# fig_2D = m.force_field()
# for xi, yi, t, figa in fig_2D:
#     figa.show()
