from SimplePopulationClassCP import SimplePopulation

"""
Without density dependence (d2 = 0)
Single, instantaneous perturbation 

d2_amplitude should be between 0 and 1
"""

# Build an experiment whose starting point is the equilibrium of old_params.
old_params1 = {'r': 0.3, 'd1': 0.003, 'd2': 0.0, 'm': 0.55}
old_params2 = {'r': 0.3, 'd1': 0.003, 'd2': 0.0, 'm': 0.55}
old_params3 = {'r': 0.3, 'd1': 0.001, 'd2': 0.0024, 'm': 2}

new_params1  = {'r': 0.05,  'd1': 0.001, 'd2': 0.0, 'm': 2}
new_params2 =  {'r': 0.05,  'd1': 0.001, 'd2': 0.0024, 'm': 2}
new_params3 =  {'r': 0.05,  'd1': 0.001, 'd2': 0.0024, 'm': 2}

time_points = [0.1, 5, 100]
T = 100

### First experiment ###
print("First experiment")
m1 = SimplePopulation(old_params1, new_params1, time_points=time_points)
print("     Starting stochastic simulations.....")
m1.runStochasticSimulations(dt = 0.01, t = T)
print("     Starting DME.....")
m1.runDME(nt = 1000, t = T)

fig_moments = m1.plot_moments_combined()
fig_moments.show()

fig_forces = m1.plot_forces_combined()
fig_forces.show()

fig_distr = m1.plot_distributions()
fig_distr.show()

del(m1, fig_moments, fig_forces, fig_distr)

### Second experiment ###
print("Second experiment")
m2 = SimplePopulation(old_params1, new_params2, time_points=time_points)
print("     Starting stochastic simulations.....")
m2.runStochasticSimulations(dt = 0.001, t = T)
print("     Starting DME.....")
m2.runDME(nt = 1000, t = T)

fig_moments = m2.plot_moments_combined()
fig_moments.show()

fig_forces = m2.plot_forces_combined()
fig_forces.show()

fig_distr = m2.plot_distributions()
fig_distr.show()

del(m2, fig_moments, fig_forces, fig_distr)

### Third experiment ###
print("Second experiment")
m3 = SimplePopulation(old_params1, new_params3, time_points=time_points, d2_amplitude=0.0024, perturbation_rate=0.25)
print("     Starting stochastic simulations.....")
m3.runStochasticSimulations(dt = 0.001, t = T)
print("     Starting DME.....")
m3.runDME(nt = 1000, t = T)

fig_moments = m3.plot_moments_combined()
fig_moments.show()

fig_forces = m3.plot_forces_combined()
fig_forces.show()

fig_distr = m3.plot_distributions()
fig_distr.show()