from AlleePopulationClass import AlleePopulation

"""
Experiment A.1:
Kc: 800 -> 700
"""

# Build an experiment whose starting point is the equilibrium of old_params.
old_params = {'r': 0.12, 'T': 3, 'Kc': 800, 'm': 10, 'phi1': 0, 'phi2': 0, 'S': 100}
new_params = {'r': 0.12, 'T': 3, 'Kc': 700, 'm': 10, 'phi1': 0, 'phi2': 0, 'S': 100}

m = AlleePopulation(old_params, new_params, sigma=1.0, time_points=[0.01, 1, 10])

print("Starting stochastic simulations.....")
m.runStochasticSimulations(dt = 0.001, t = 1)

print("Starting DME.....")
m.runDME(nt = 100,
         t = 1,
         rcond=1e-06,
         null_rate=1e02)

# Plot results
fig_moments = m.plot_moments()
fig_moments.show()

fig_forces = m.plot_forces()
fig_forces.show()

fig_distr = m.plot_distributions()
fig_distr.show()
