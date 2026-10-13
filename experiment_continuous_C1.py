from AlleePopulationClassContinuousPerturbation import AlleePopulationCP

"""
Experiment C:
Only changing T

Micro-prob doesn't follow (T: 3 -> 1 or T : 1 -> 3) (rcond = 1e-04)
"""

# Build an experiment whose starting point is the equilibrium of old_params.
old_params = {'r': 0.12, 'T': 3, 'Kc': 800, 'm': 10, 'phi1': 1e-04, 'phi2': 1e-05, 'S': 100}
new_params = {'r': 0.24, 'T': 1.5, 'Kc': 900, 'm': 10, 'phi1': 2e-04, 'phi2': 5e-06, 'S': 100}

o = AlleePopulationCP(old_params,
                      new_params,
                      1.0,
                      perturbation_rate=1,
                      kc_amplitude=10)

# Slow:     perturbation_rate=1, amplitude=10
# Medium:   perturbation_rate=2, amplitude=50
# Fast:     perturbation_rate=3, amplitude=100

# Run direct simulations and DME
print("Starting stochastic simulations.....")
o.runStochasticSimulations(dt = 0.001, t = 10)

print("Starting DME.....")
o.runDME(nt = 1000,
         t = 10,
         rcond=1e-06,
         null_rate=1e03)

# Plot results
fig_moments = o.plot_moments()
fig_moments.show()

fig_forces = o.plot_forces()
fig_forces.show()

# fig_distr = o.plot_distributions()
# fig_distr.show()