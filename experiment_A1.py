from AlleePopulationClass import AlleePopulation

import numpy as np
import matplotlib.pyplot as plt

"""
Experiment A
"""

T = 10
nt = 1000

# Build an experiment whose starting point is the equilibrium of old_params.
old_params = {'r': 0.24, 'T': 10, 'Kc': 100, 'm': 0.55, 'phi1': 0, 'phi2': 0, 'S': 50}
new_params = {'r': 0.12, 'T': 5, 'Kc': 50, 'm': 1, 'phi1': 0, 'phi2': 0, 'S': 50}

m = AlleePopulation(old_params, new_params, sigma=1.0, time_points=[0.01, 0.1, 0.2, 10])

print("Starting stochastic simulations.....")
m.runStochasticSimulations(dt = 0.001, t = T)

print("Starting DME.....")
m.runDME(nt = nt,
         t = T,
         rcond=1e-06,
         null_rate=10)

#Plot results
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
direction_times = []

for result in results:
    unresolved_count = result["unresolved_directions"].shape[1]

    if unresolved_count != previous_count:
        print(
            f"Time {result['time']:.6g}: "
            f"{unresolved_count} unresolved direction(s)"
        )
        direction_times.append(result["time"])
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

plt.rcParams["font.size"] = 14

fig, axs = plt.subplots(2, 2, figsize=(8, 5), sharex=True)
axs = axs.flat

for i, ax in enumerate(axs):
    ax.plot(times, covs[i], lw=3, label="covariance-driven")
    ax.plot(times, nulls[i], lw=3, label="relaxation")

    for t_dir in direction_times[-1:]:
        ax.axvline(t_dir, color="black", linestyle="--")

    ax.set_xlabel("Time")
    ax.set_xscale("log")
    ax.set_ylabel(rf"$\frac{{\mathrm{{d}}\alpha_{{{i+1}}}}}{{\mathrm{{d}}t}}$", fontsize=18)
    ax.legend(fontsize=10, loc="upper right")
    ax.tick_params(axis="both", labelsize=11)

fig.tight_layout()
plt.show()