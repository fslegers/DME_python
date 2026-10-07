from AlleePopulationClass import AlleePopulation

"""
Experiment B
"""

# Build an experiment whose starting point is the equilibrium of old_params.
old_params = {'r': 0.12, 'T': 3, 'Kc': 800, 'm': 10, 'phi1': 0.0001, 'phi2': 0.000001, 'S': 100}
new_params = {'r': 0.12, 'T': 3, 'Kc': 800, 'm': 10, 'phi1': 0.0002, 'phi2': 0.000001, 'S': 100}

o = AlleePopulation(old_params, new_params, 1.0, time_points=[0.01, 0.05, 0.1, 0.4])
o.runStochasticSimulations(dt = 0.001, t = 10)
o.runDME(dt = 0.001, t = 10, rcond=1e-06, null_rate=0.1)

# Plot results
fig_moments = o.plot_moments()
fig_moments.show()

fig_forces = o.plot_forces()
fig_forces.show()

fig_distr = o.plot_distributions()
fig_distr.show()

# fig_2D = o.force_field()
# for xi, yi, t, figa in fig_2D:
#     figa.show()