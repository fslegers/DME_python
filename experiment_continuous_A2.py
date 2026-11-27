from AlleePopulationClassCP import AlleePopulationCP

"""
Experiment B
"""

# Build an experiment whose starting point is the equilibrium of old_params.
old_params = {'r': 0.12, 'T': 3, 'Kc': 800, 'm': 10, 'phi1': 0.0001, 'phi2': 0.000001, 'S': 100}
new_params = {'r': 0.12, 'T': 3, 'Kc': 800, 'm': 10, 'phi1': 0.0001, 'phi2': 0.000001, 'S': 100}

o = AlleePopulationCP(old_params,
                      new_params,
                      1.0,
                      perturbation_rate=3,
                      kc_amplitude=100
                      )

# Slow:     perturbation_rate=1, amplitude=10
# Medium:   perturbation_rate=2, amplitude=50
# Fast:     perturbation_rate=3, amplitude=100

print("Starting stochastic simulations.....")
o.runStochasticSimulations(dt = 0.001, t = 15)

print("Starting DME.....")
o.runDME(nt = 1000,
         t = 15,
         rcond=1e-06,
         null_rate=1e03)

# Plot results
fig_moments = o.plot_moments()
fig_moments.show()

fig_forces = o.plot_forces()
fig_forces.show()

# fig_distr = o.plot_distributions()
# fig_distr.show()
#
# fig_2D = o.force_field()
# for xi, yi, t, figa in fig_2D:
#     figa.show()