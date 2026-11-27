import numpy as np
import matplotlib.pyplot as plt


def plot_update_components(
    model,
    T,
    nt,
    n_components=4,
    figsize=(8, 5),
    font_size=14,
    show=True,
):
    """
    Plot covariance-driven and relaxation contributions to the force updates.

    Parameters
    ----------
    model : object
        Model object with a `null_directions_analysis` method and a
        `null_rate` attribute.
    T : float
        Final time or time parameter passed to `null_directions_analysis`.
    nt : int
        Number of time points passed to `null_directions_analysis`.
    n_components : int, default=4
        Number of force components to plot.
    figsize : tuple, default=(8, 5)
        Figure size.
    font_size : int, default=14
        Base font size.
    show : bool, default=True
        Whether to display the figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The generated figure.
    axs : numpy.ndarray
        Flattened array of subplot axes.
    results : list
        Results from `null_directions_analysis`.
    direction_times : list
        Times at which the number of unresolved directions changed.
    """

    # Run the null-direction analysis.
    null_directions = model.null_directions_analysis(T, nt)
    results = null_directions["analyses"]

    # Identify times at which the number of unresolved directions changes.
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

    # Store the update contributions for each force component.
    times = []
    covariance_updates = [[] for _ in range(n_components)]
    null_updates = [[] for _ in range(n_components)]

    for result in results:
        covariance_update = np.asarray(result["covariance_update"])
        null_contribution = (
            model.null_rate * np.asarray(result["null_update"])
        )

        times.append(result["time"])

        for i in range(n_components):
            covariance_updates[i].append(covariance_update[i])
            null_updates[i].append(null_contribution[i])

    # Create the subplot grid.
    plt.rcParams["font.size"] = font_size

    fig, axs = plt.subplots(
        2,
        2,
        figsize=figsize,
        sharex=True,
    )
    axs = np.asarray(axs).flat

    # Plot each force component.
    for i, ax in enumerate(axs):
        ax.plot(
            times,
            covariance_updates[i],
            lw=3,
            label="covariance-driven",
        )
        ax.plot(
            times,
            null_updates[i],
            lw=3,
            label="relaxation",
        )

        # Mark the latest change in the number of unresolved directions.
        for t_dir in direction_times[-1:]:
            ax.axvline(
                t_dir,
                color="black",
                linestyle="--",
            )

        ax.set_xscale("log")
        ax.set_xlabel("Time")
        ax.set_ylabel(
            rf"$\frac{{\mathrm{{d}}\alpha_{{{i+1}}}}}{{\mathrm{{d}}t}}$",
            fontsize=18,
        )
        ax.tick_params(axis="both", labelsize=11)

    # Gather unique legend entries across all subplots.
    handles, labels = [], []

    for ax in axs:
        ax_handles, ax_labels = ax.get_legend_handles_labels()

        for handle, label in zip(ax_handles, ax_labels):
            if label not in labels:
                handles.append(handle)
                labels.append(label)

    # Add one shared legend below the subplot grid.
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.03),
            ncol=len(labels),
            frameon=False,
            fontsize=10,
        )

    # Reserve space for the shared legend.
    fig.tight_layout(rect=(0, 0.08, 1, 1))

    if show:
        plt.show()

    return fig, axs, results, direction_times