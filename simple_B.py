from SimplePopulationClassCP import SimplePopulation

"""
Hysteresis
"""

# Build an experiment whose starting point is the equilibrium of old_params.
old_params = {'r': 0.3,  'd1': 0.001, 'd2': 0.0008, 'm': 0.55}
new_params = {'r': 0.05, 'd1': 0.003, 'd2': 0.0024, 'm': 2}

time_points = [0.02, 10, 20, 30]
T = 10

# Initial integration
m = SimplePopulation(old_params, new_params, time_points=time_points)
m.runStochasticSimulations(dt = 0.01, t = T)
m.runDME(nt = 1000, t = T)

# Reversing parameters
m.old_parmas = new_params
m.new_params = old_params
m.runStochasticSimulations(dt = 0.01, t = T)
m.runDME(nt = 1000, t = T)

# Reversing back
m.new_params = new_params
m.old_params = old_params
m.runStochasticSimulations(dt = 0.01, t = T)
m.runDME(nt = 1000, t = T)

fig_moments = m.plot_moments_combined()
fig_moments.show()

fig_forces = m.plot_forces_combined(log_scale=False)
fig_forces.show()

fig_distr = m.plot_distributions()
fig_distr.show()