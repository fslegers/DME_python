from AlleePopulationClass import AlleePopulation

from matplotlib import pyplot as plt
import numpy as np

def plot_stationary_comparison(models, labels=None, T=100, bins=75, npdf=500,
                               colors=None, figsize=(6, 4.5)):
    """Stochastic histograms (bars) at t = T for several models in one figure,
    overlaid with the stationary DME MaxEnt p(n) (lines) computed from the
    true forces, forces(params_at(T), avN). One colour per model."""
    if labels is None:
        labels = [f"model {i+1}" for i in range(len(models))]
    if colors is None:
        cmap = plt.get_cmap("tab10")
        colors = [cmap(i) for i in range(len(models))]

    def snapshot_at(model, t):
        """Saved stochastic snapshot closest to time t."""
        return min(model.full_stochastic_distributions,
                   key=lambda d: abs(d["time"] - t))

    pops = [np.asarray(snapshot_at(m, T)["populations"], float) for m in models]

    # shared x-range and bins across all models
    allpops = np.concatenate(pops)
    lo, hi = allpops.min() * 0.99, allpops.max() * 1.01
    edges = np.linspace(lo, hi, bins + 1)
    n_grid = np.linspace(max(lo, 1e-9), hi, npdf)

    fig, ax = plt.subplots(figsize=figsize)
    for m, p, lab, c in zip(models, pops, labels, colors):
        ax.hist(p, bins=edges, density=True, color=c, alpha=0.3,
                edgecolor="gray")

        # DME solution with the TRUE forces at T; avN comes from the
        # stochastic simulation (mean population at the end of the run)
        true_forces = m.forces(m.new_params, m.avN)
        ax.plot(n_grid, m._maxent_pdf(n_grid, true_forces), "-", color=c,
                lw=2.5, label=lab)

    ax.set_xlabel(r"$n (t = 100)$", fontsize=22)
    ax.set_ylabel("pdf", fontsize=22)
    ax.tick_params(axis="both", labelsize=20)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, 0.175)
    ax.legend(title=r'$(r, T, K, \varphi_1, \varphi_2, m)$', frameon=False, loc="upper right", fontsize=13, title_fontsize=13)
    fig.tight_layout()
    return fig

# Build an experiment whose starting point is the equilibrium of old_params.
params0 = {'r': 0.12, 'T': 5, 'Kc': 100, 'm': 0.55, 'phi1': 0, 'phi2': 0, 'S': 50}
params1 = {'r': 0.12, 'T': 10, 'Kc': 50, 'm': 0.55, 'phi1': 0, 'phi2': 0, 'S': 50}
params2 = {'r': 0.24, 'T': 10, 'Kc': 100, 'm': 1, 'phi1': 0, 'phi2': 0.00001, 'S': 50}
params3 = {'r': 0.24, 'T': 10, 'Kc': 100, 'm': 1, 'phi1': 0.0001, 'phi2': 0.00001, 'S': 50}
params4 = {'r': 0.24, 'T': 10, 'Kc': 100, 'm': 1, 'phi1': 0.0001, 'phi2': 0.000005, 'S': 50}
params5 = {'r': 0.24, 'T': 10, 'Kc': 50, 'm': 10, 'phi1': 0.0001, 'phi2': 0.00005, 'S': 50}

time_points = [100]
dt = 0.001
T = 100

### Zero simulation ###
print("Zero simulation")
m0 = AlleePopulation(params0, params0, sigma=1.0, time_points=time_points)
m0.runStochasticSimulations(dt = dt, t = T)

### First simulation ###
print("First simulation")
m1 = AlleePopulation(params1, params1, sigma=1.0, time_points=time_points)
m1.runStochasticSimulations(dt = dt, t = T)

### Second simulation ###
print("Second simulation")
m2 = AlleePopulation(params2, params2, sigma=1.0, time_points=time_points)
m2.runStochasticSimulations(dt = dt, t = T)

### Third simulation ###
print("Third simulation")
m3 = AlleePopulation(params3, params3, sigma=1.0, time_points=time_points)
m3.runStochasticSimulations(dt = dt, t = T)

### Fourth simulation ###
print("Fourth simulation")
m4 = AlleePopulation(params4, params4, sigma=1.0, time_points=time_points)
m4.runStochasticSimulations(dt = dt, t = T)

### Fifth simulation ###
print("Fifth simulation")
m5 = AlleePopulation(params5, params5, sigma=1.0, time_points=time_points)
m5.runStochasticSimulations(dt = dt, t = T)

### Plot stationary solutions of m1, m2, m3
print("Plotting stationary solutions")
fig = plot_stationary_comparison(
    [m0, m1, m2, m3, m4, m5],
    labels=[
        r"$(0.12, 5, 100, 0, 0, 0.55)$",
        r"$(0.12, 10, 50, 0, 0, 0.55)$",
        r"$(0.24, 10, 150, 0.0, 0.00001, 1)$",
        r"$(0.24, 10, 150, 0.0001, 0.000001, 1)$",
        r"$(0.24, 10, 150, 0.0001, 0.0000005, 1)$",
        r"$(0.24, 10, 75, 0.0001, 0.00005, 10)$",
    ],
    T=T,
    figsize=(10, 5)
)
plt.show()
