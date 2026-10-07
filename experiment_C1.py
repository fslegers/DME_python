from AlleePopulationClass import AlleePopulation

"""
Experiment C:
Only changing T

Micro-prob doesn't follow (T: 3 -> 1 or T : 1 -> 3) (rcond = 1e-04)
"""

# Build an experiment whose starting point is the equilibrium of old_params.
old_params = {'r': 0.12, 'T': 3, 'Kc': 800, 'm': 10, 'phi1': 1e-04, 'phi2': 1e-05, 'S': 100}
new_params = {'r': 0.24, 'T': 1.5, 'Kc': 900, 'm': 10, 'phi1': 2e-04, 'phi2': 5e-06, 'S': 100}
o = AlleePopulation(old_params, new_params, 1.0)

# Run direct simulations and DME
o.runStochasticSimulations(dt = 0.01, t = 1)
o.runDME(dt = 0.01, t = 1, rcond=1e-06, null_rate=0.1)

# Plot results
fig_moments = o.plot_moments()
fig_moments.show()

fig_forces = o.plot_forces()
fig_forces.show()

fig_distr = o.plot_distributions()
fig_distr.show()