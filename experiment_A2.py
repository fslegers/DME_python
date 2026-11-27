from AlleePopulationClass import AlleePopulation

import numpy as np
import matplotlib.pyplot as plt

"""
Experiment A2
"""

# # Build an experiment whose starting point is the equilibrium of old_params.
# old_params = {'r': 0.12, 'T': 3, 'Kc': 800, 'm': 10, 'phi1': 0.0001, 'phi2': 0.000001, 'S': 100}
# new_params = {'r': 0.12, 'T': 3, 'Kc': 700, 'm': 10, 'phi1': 0.0001, 'phi2': 0.000001, 'S': 100}

old_params = {'r': 0.12, 'T': 3, 'Kc': 100, 'm': 2, 'phi1': 0.005, 'phi2': 0.00005, 'S': 50}
new_params = {'r': 0.12, 'T': 3, 'Kc': 75, 'm': 2, 'phi1': 0.005, 'phi2': 0.00005, 'S': 50}

T = 10
nt = 100


m = AlleePopulation(old_params, new_params, 1.0, time_points=[0.01, 0.05, 10])
m.runStochasticSimulations(dt = 0.001, t = T)
m.runDME(nt = nt, t = T, rcond=1e-06, null_rate=50)

# Plot results
fig_moments = m.plot_moments()
fig_moments.show()

fig_forces = m.plot_forces()
fig_forces.show()

fig_distr = m.plot_distributions()
fig_distr.show()

# Additional analysis
null_directions = m.null_directions_analysis(T, nt)

results = null_directions["analyses"]

# Report the initial unresolved count and each subsequent change.
previous_count = None

for result in results:
    unresolved_count = result["unresolved_directions"].shape[1]

    if unresolved_count != previous_count:
        print(
            f"Time {result['time']:.6g}: "
            f"{unresolved_count} unresolved direction(s)"
        )
        previous_count = unresolved_count

print("No further changes in the number of unresolved direction(s).")

# Calculate relative update norms.
times = []
covariance_a1, null_a1 = [], []
covariance_a2, null_a2 = [], []
covariance_a3, null_a3 = [], []
covariance_a4, null_a4 = [], []

covs = [covariance_a1, covariance_a2, covariance_a3, covariance_a4]
nulls = [null_a1, null_a2, null_a3, null_a4]

for result in results:
    for i in range(4):
        covariance_update = np.asarray(result["covariance_update"])
        null_contribution = m.null_rate * np.asarray(result["null_update"])
        rhs = np.asarray(result["rhs"])

        if i == 0:
            times.append(result["time"])

        covs[i].append(covariance_update[i])
        nulls[i].append(null_contribution[i])

plt.rcParams['font.size'] = 18
for i in range(4):
    plt.plot(        times,
        covs[i],
        marker="o",
        label=f"Covariance update"
    )
    plt.plot(
        times,
        nulls[i],
        marker="o",
        label=f"Null update"
    )

    plt.xlabel("Time")
    plt.xscale("log")
    plt.ylabel(f"a{i+1} update")
    plt.legend()
    plt.tight_layout()
    plt.show()