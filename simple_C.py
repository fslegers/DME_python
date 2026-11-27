from SimplePopulationClassCP import SimplePopulation

"""
Violation of lower bound on migration rate: m < 1/2?
"""

# Build an experiment whose starting point is the equilibrium of old_params.
old_params = {'r': 0.05, 'd1': 0.001, 'd2': 0.0008, 'm': 1}
new_params  = {'r': 0.1,  'd1': 0.0005, 'd2': 0.0024, 'm': 0.35}

time_points = [1, 5, 10]
T = 10

### First experiment ###
m1 = SimplePopulation(old_params, new_params, time_points=time_points)

print("Starting stochastic simulations.....")
m1.runStochasticSimulations(dt = 0.01, t = T)

print("Starting DME.....")
m1.runDME(nt = 100, t = T)

fig_moments = m1.plot_moments_combined()
fig_moments.show()

fig_forces = m1.plot_forces_combined()
fig_forces.show()

fig_distr = m1.plot_distributions()
fig_distr.show()