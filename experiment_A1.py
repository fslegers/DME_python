from AlleePopulationClass import AlleePopulation

"""
Experiment A.1:
Kc: 800 -> 700
"""

# Build an experiment whose starting point is the equilibrium of old_params.
old_params = {'r': 0.12, 'T': 3, 'Kc': 800, 'm': 10, 'phi1': 0, 'phi2': 0, 'S': 100}
new_params = {'r': 0.12, 'T': 3, 'Kc': 700, 'm': 10, 'phi1': 0, 'phi2': 0, 'S': 100}

m = AlleePopulation(old_params, new_params, 1.0, time_points=[])   # Als je de distributies wilt zien op bepaalde tijdstippen, moet je hier een lijst van tijdstippen invullen

print("Starting stochastic simulations.....")
m.runStochasticSimulations(dt = 0.001, t = 1)    # dit duurt best lang, dus heb ik voor nu t even kleiner gemaakt dan in runDME

# Met deze parameters zou er vrij snel iets geplot moeten worden:
print("Starting DME.....")
m.runDME(dt = 0.001,
         t = 1,
         rcond=1e-06,                    # threshold value for eigenvalues
         null_rate=1,                 # relaxation rate λ
         rtol=1e-03,                     # relative tolerance (default in mijn code: 1e-06, default in scipy.integrate: 1e-03)
         atol=1e-06)                     # absolute tolerance (default in mijn code: 1e-08, default in scipy.integrate: 1e-06)

# print(m.effective_forces)
# print(m.target_forces)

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
