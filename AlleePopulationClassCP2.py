import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import functools
from matplotlib.lines import Line2D

class AlleePopulationCP:

    def __init__(self, old_params, new_params, sigma=1,
                 perturbation_rate_K=1,
                 perturbation_rate_1=1,
                 perturbation_rate_2=1,
                 amplitude_K=0,
                 amplitude_1=0,
                 amplitude_2=0,
                 time_points=[],
                 xlo=-40,
                 xhi=40,
                 ngrid=20001):

        # --- inputs --------------------------------------------------------------
        self.old_params = old_params      # dict: r, T, Kc, m, phi1, phi2, S
        self.new_params = new_params      # dict: same keys, perturbed values
        self.sigma = sigma
        self.perturbation_rate_K = perturbation_rate_K
        self.perturbation_rate_1 = perturbation_rate_1
        self.perturbation_rate_2 = perturbation_rate_2
        self.amplitude_K = amplitude_K
        self.amplitude_1 = amplitude_1
        self.amplitude_2 = amplitude_2

        self.time_points = time_points    # At what times do we want to plot results?
        self.rcond = 1e-06                # Threshold value below which singular values are considered zero
        self.null_rate = 1.0              # Relaxation rate in unresolved directions of C

        # Some parameters for computation of expectations
        self.xlo = xlo
        self.xhi = xhi
        self.ngrid = ngrid

        # --- histories: one record (dict) per saved time step --------------------------------------
        self.dme_history = []             # keys: time, effective_forces, target_forces, expectations
        self.stochastic_history = []      # keys: time, expectations, stdevs
        self.full_stochastic_distributions = [] # to save the full stochastic distributions at a few time points

        # --- current state at t = 0 --------------------------------------------
        self.time = 0.0
        self.avN = self.equilibrium_avN()  # current mean abundance <n>
        self.effective_forces = self.forces(old_params)
        self.target_forces = self.forces(self.params_at(self.time))
        self.expectations = self.compute_expectations(self.effective_forces)
        self.B_matrix = self.fillB(self.expectations)
        self.C_matrix = self.fillC(self.expectations)

    def params_at(self, abs_time):
        """new_params with the time-dependent Kc at absolute time abs_time."""
        p = self.new_params.copy()
        p["K"] = self.new_params["K"] + self.amplitude_K * np.sin(self.perturbation_rate_K * abs_time)
        p["phi1"] = self.new_params["phi1"] + self.amplitude_1 * np.sin(self.perturbation_rate_1 * abs_time)
        p["phi2"] = self.new_params["phi2"] + self.amplitude_2 * np.sin(self.perturbation_rate_2 * abs_time)
        return p

    def equilibrium_avN(self, ntraj=100000, dt=0.001, chunk=0.05, tol=1e-6, max_chunks=500):
        """
        Estimates the equilibrium mean abundance corresponding to the initial parameter values.
        It runs stochastic simulation until the mean abundance stops converges.
        """
        rng = np.random.default_rng()
        n0 = rng.uniform(1.0, self.old_params["Kc"], size=ntraj) # sample random initial populations
        n = np.asarray(n0, float)
        prev = n.mean()

        for i in range(max_chunks):
            n = self.runStochasticSimulations(dt, chunk, ntraj=ntraj, n0=n,
                                              params=self.old_params, record=False)
            cur = n.mean()
            if abs(cur - prev) <= tol * max(1.0, abs(cur)):
                return cur
            prev = cur
        return cur


    def forces(self, p, avN=None):
        """
        Converts parameters into forces
        """
        r, T, Kc, m = p["r"], p["T"], p["Kc"], p["m"]
        phi1, phi2, S = p["phi1"], p["phi2"], p["S"]

        if avN is None:
            n = self.avN
        else:
            n = avN

        return [
            -r + phi1 * S * n,
            r / T + r / Kc - phi1 - phi2 * S * n,
            phi2 - r / (T * Kc),
            m
        ]


    @functools.lru_cache(maxsize=4)
    def _grid(self):
        """
        Helper function for compute_expectations
        Returns a coarse x grid and the four observable functions evaluated on it.
        """
        x = np.linspace(self.xlo, self.xhi, self.ngrid)
        n = np.exp(x)
        basis = np.vstack([n, n ** 2 / 2, n ** 3 / 3, x])
        return x, basis


    def compute_expectations(self, effective_forces,
                             cutoff=45.0, npts=200, maxlevel=20):
        """
        Compute moments for the MaxEnt density with forces [a1, a2, a3, a4].
        First, a coarse grid finds the part of the domain that contributes to the integrals.
        Then, a finer, evenly spaced grid is used for integration.
        """
        forces = np.asarray(effective_forces, dtype=float)
        force_scale = 2.0 / self.sigma ** 2

        # Use a coarse grid to find the region that contributes to the moments.
        coarse_x, coarse_basis = self._grid()
        coarse_exponent = force_scale * (forces @ coarse_basis)

        keep = np.zeros(coarse_x.size, dtype=bool)
        for power in range(-1, 7):
            log_integrand = coarse_exponent + power * coarse_x
            keep |= log_integrand >= log_integrand.max() - cutoff

        kept_indices = np.flatnonzero(keep)
        left_index = max(kept_indices[0] - 1, 0)
        right_index = min(kept_indices[-1] + 1, self.ngrid - 1)

        # Choose a finer grid with about npts points across the selected region.
        coarse_spacing = (self.xhi - self.xlo) / (self.ngrid - 1)
        region_width = coarse_x[right_index] - coarse_x[left_index]
        refinement_level = int(np.ceil(np.log2(npts * coarse_spacing / region_width)))

        refinement_level = int(np.clip(refinement_level, 0, maxlevel))
        spacing = coarse_spacing / 2 ** refinement_level

        # Keep the fine grid aligned with the original grid.
        first_point = int(np.floor((coarse_x[left_index] - self.xlo) / spacing))
        last_point = int(np.ceil((coarse_x[right_index] - self.xlo) / spacing))
        x = self.xlo + spacing * np.arange(first_point, last_point + 1)

        # Evaluate the exponent and density weights on the fine grid.
        n = np.exp(x)
        basis = np.vstack([n, n ** 2 / 2, n ** 3 / 3, x])
        exponent = force_scale * (forces @ basis)

        # Subtract the maximum before exponentiating to avoid overflow.
        max_exponent = exponent.max()
        weights = np.exp(exponent - max_exponent)
        normalizer = np.trapezoid(weights, x)
        log_normalizer = np.log(normalizer) + max_exponent

        def positive_expectation(log_factor):
            """Compute an expectation of a positive factor using a shifted exponent."""
            log_integrand = exponent + log_factor
            shift = log_integrand.max()
            integral = np.trapezoid(np.exp(log_integrand - shift), x)
            return np.exp(np.log(integral) + shift - log_normalizer)

        def signed_expectation(factor):
            """Compute an expectation when the factor may be negative."""
            return np.trapezoid(factor * weights, x) / normalizer

        moments = {f"n{power}": positive_expectation(power * x)
                   for power in range(1, 7)}
        moments["1/n"] = positive_expectation(-x)
        moments["logn"] = signed_expectation(x)
        moments["log2n"] = signed_expectation(x ** 2)
        moments["nlogn"] = signed_expectation(n * x)
        moments["n2logn"] = signed_expectation(n ** 2 * x)
        moments["n3logn"] = signed_expectation(n ** 3 * x)

        # Center each basis function before multiplying. This avoids subtracting
        # two nearly equal values when the density is very narrow.
        mean_basis = np.trapezoid(basis * weights, x, axis=1) / normalizer
        centered_basis = basis - mean_basis[:, None]

        for p in range(4):
            for q in range(p, 4):
                covariance = np.trapezoid(
                    centered_basis[p] * centered_basis[q] * weights, x
                ) / normalizer
                moments[f"covA_{p + 1}{q + 1}"] = covariance

        return moments


    def _sample_from_maxent(self, forces, n_samples, rng):
        """
        Function that samples from the MaxEnt density with forces [a1, a2, a3, a4].
        """
        a1, a2, a3, a4 = forces
        force_scale = 2.0 / self.sigma ** 2
        x = np.linspace(self.xlo, self.xhi, self.ngrid)
        ex = np.exp(x)
        G = force_scale * (a1 * ex + a2 * ex ** 2 / 2 + a3 * ex ** 3 / 3 + a4 * x)
        w = np.exp(G - G.max())
        cdf = np.cumsum(w)
        cdf /= cdf[-1]
        x_samp = np.interp(rng.random(n_samples), cdf, x)
        return np.exp(x_samp)


    @staticmethod
    def _empirical_moments(n):
        """
        Computes the empirical moments given a set of abundances.
        """
        e = {f"n{j}": np.mean(n ** j) for j in range(1, 4)}
        nl = n[n > 0]
        ln = np.log(nl)
        e["logn"] = np.mean(ln)
        return e


    @staticmethod
    def _empirical_stdevs(n):
        """
        Computes the empirical standard deviations of the moments given a set of abundances.
        """
        e = {f"n{j}": np.std(n ** j) for j in range(1, 4)}
        nl = n[n > 0]
        ln = np.log(nl)
        e["logn"] = np.std(ln)
        return e


    #####################################################################
    ###                              DME                              ###
    #####################################################################
    def fillB(self, expectations):
        """B matrix of the DME update."""
        e = expectations
        n1, n2, n3, n4, n5 = e["n1"], e["n2"], e["n3"], e["n4"], e["n5"]
        return np.array([
            [n1, n2, n3, 1.0],
            [n2, n3, n4, n1],
            [n3, n4, n5, n2],
            [1.0, n1, n2, e["1/n"]],
        ])

    def fillC(self, expectations):
        """C = (2/sigma^2) * Cov(A), with A = (n, n^2/2, n^3/3, log n)"""
        e = expectations
        if "covA_11" in e:  # centered integrals from compute_expectations
            cov = np.empty((4, 4))
            for p in range(4):
                for q in range(p, 4):
                    cov[p, q] = cov[q, p] = e[f"covA_{p + 1}{q + 1}"]
            return (2.0 / self.sigma ** 2) * cov

        # # fallback: raw-moment formula (loses accuracy for narrow densities)
        e = expectations
        n1, n2, n3, n4, n5, n6 = e["n1"], e["n2"], e["n3"], e["n4"], e["n5"], e["n6"]
        cov = np.array([
            [n2 - n1 ** 2,
             0.5 * (n3 - n1 * n2),
             (1 / 3) * (e["n4"] - e["n1"] * e["n3"]),
             e["nlogn"] - e["n1"] * e["logn"]],
            [0.5 * (e["n3"] - e["n2"] * e["n1"]),
             0.25 * (e["n4"] - e["n2"] ** 2),
             (1 / 6) * (e["n5"] - e["n2"] * e["n3"]),
             0.5 * (e["n2logn"] - e["n2"] * e["logn"])],
            [(1 / 3) * (e["n4"] - e["n3"] * e["n1"]),
             (1 / 6) * (e["n5"] - e["n3"] * e["n2"]),
             (1 / 9) * (e["n6"] - e["n3"] ** 2),
             (1 / 3) * (e["n3logn"] - e["n3"] * e["logn"])],
            [e["nlogn"] - e["logn"] * e["n1"],
             0.5 * (e["n2logn"] - e["logn"] * e["n2"]),
             (1 / 3) * (e["n3logn"] - e["logn"] * e["n3"]),
             e["log2n"] - e["logn"] ** 2],
        ])
        return (2.0 / self.sigma ** 2) * cov

    @staticmethod
    def _split(C, rcond):
        """Split the scaled covariance matrix into resolved and unresolved directions."""
        C = np.asarray(C, dtype=float)

        # Scale each force by the square root of its covariance diagonal.
        scale = np.sqrt(np.abs(np.diag(C)))
        scale[scale == 0.0] = 1.0
        scaled_C = C / np.outer(scale, scale)

        # Keep singular values above the relative cutoff.
        U, singular_values, Vt = np.linalg.svd(scaled_C)
        if singular_values[0] > 0.0:
            rank = np.count_nonzero(
                singular_values > rcond * singular_values[0]
            )
        else:
            rank = 0

        resolved_left = U[:, :rank]
        resolved_right = Vt[:rank].T
        unresolved_right = Vt[rank:].T

        return scale, resolved_left, singular_values, resolved_right, unresolved_right

    def _dme_parts(self, t, effective_forces):
        """Calculate covariance-driven and null-space force updates."""
        effective_forces = np.asarray(effective_forces, dtype=float)

        expectations = self.compute_expectations(effective_forces)

        target_params = self.new_params.copy()
        target_params["K"] = self.new_params["K"] + self.amplitude_K * np.sin(self.perturbation_rate_K * abs_time)
        target_params["phi1"] = self.new_params["phi1"] + self.amplitude_1 * (np.sin((self.time + t) * self.perturbation_rate_1))
        target_params["phi2"] = self.new_params["phi2"] + self.amplitude_2 * (np.sin((self.time + t) * self.perturbation_rate_2))

        target_forces = np.asarray(
            self.forces(self.params_at(self.time + t), expectations["n1"]), dtype=float)

        force_difference = target_forces - effective_forces

        # Singular-value decomposition of the covariance matrix.
        covariance = self.fillC(expectations)
        scale, left, singular_values, resolved, unresolved = self._split(
            covariance, self.rcond
        )

        # Solve the covariance-based update using the resolved directions.
        scaled_difference = (self.fillB(expectations) @ force_difference) / scale

        covariance_update = np.zeros(4)
        rank = resolved.shape[1]
        if rank > 0:
            covariance_update = (resolved @ ((left.T @ scaled_difference) / singular_values[:rank])) / scale

        # Relaxation dynamics in unresolved directions.
        null_update = (unresolved @ (unresolved.T @ (scale * force_difference))) / scale

        return covariance_update, null_update, force_difference, singular_values, rank

    def _dme_rhs(self, _t, eff):
        """Returns the rate of change of all four effective forces."""
        cov, null, *_ = self._dme_parts(_t, eff)
        return cov + self.null_rate * null

    def runDME(self, nt, t, rcond=1e-6, rtol=1e-5,
               atol=1e-7, null_rate=0.0):
        """
        Integrate the DME equations for all four effective forces.

        rcond sets the relative singular-value cutoff for the scaled covariance
        matrix. null_rate controls the update along unresolved directions.
        """
        self.rcond = float(rcond)
        self.null_rate = float(null_rate)

        initial_forces = np.asarray(self.effective_forces, dtype=float)
        # evaluation_times = np.concatenate(([0.0], np.logspace(-3, np.log10(t), nt)))
        evaluation_times = np.linspace(0.0, t, nt)

        solution = solve_ivp(
            self._dme_rhs,
            (0.0, t),
            initial_forces,
            method="LSODA",
            t_eval=evaluation_times,
            rtol=rtol,
            atol=atol,
        )

        times = solution.t
        force_values = solution.y.T

        for time, effective_forces in zip(times, force_values):
            expectations = self.compute_expectations(effective_forces)
            target_forces = self.forces(self.params_at(self.time + time), expectations["n1"])

            self.dme_history.append({
                "time": float(self.time + time),
                "effective_forces": list(effective_forces),
                "target_forces": target_forces,
                "expectations": expectations,
            })

        last = self.dme_history[-1]
        self.time = last["time"]
        self.effective_forces = last["effective_forces"]
        self.target_forces = last["target_forces"]
        self.expectations = last["expectations"]
        self.B_matrix = self.fillB(self.expectations)
        self.C_matrix = self.fillC(self.expectations)

        return self.dme_history


    def runStochasticSimulations(self, dt, t, ntraj=10000, n0=None, params=None, record=True):
        """
        Euler-Maruyama simulation of the *true* (new_params) SDE

            dn = mu(n; <n>) dt + sigma sqrt(n) dW,
            mu = a1 n + a2 n^2 + a3 n^3 + a4,
            a = forces(params, <n>),

        started from the old equilibrium (n0 ~ MaxEnt(effective_forces)).
        Appends {time, expectations} to self.stochastic_history at every saved step.
        """
        rng = np.random.default_rng()

        # if params is None:
        #     params = self.new_params
        # else:
        #     params = params

        if n0 is None:
            n0 = self._sample_from_maxent(self.effective_forces, ntraj, rng)

        n = np.asarray(n0, dtype=float).copy()

        nsteps = int(np.floor(t / dt))
        sqdt = np.sqrt(dt)

        try:
            obs_time = self.stochastic_history[-1]['time']
        except:
            obs_time = self.time

        if record:
            self.stochastic_history.append(
                {"time": obs_time, "expectations": self._empirical_moments(n), "stdevs": self._empirical_stdevs(n)}
            )

            if obs_time in self.time_points:
                self.full_stochastic_distributions.append(
                    {"time": obs_time, "populations": n}
                )

        for j in range(1, nsteps + 1):
            if params is not None:
                p = params
            else:
                p = self.params_at(obs_time)
            a1, a2, a3, a4 = self.forces(p, n.mean())

            mu = a1 * n + a2 * n ** 2 + a3 * n ** 3 + a4
            dW = rng.normal(0.0, sqdt, size=n.size)
            n = n + mu * dt + self.sigma * np.sqrt(np.maximum(n, 0.0)) * dW
            np.maximum(n, 0.0, out=n)

            #obs_time = round(obs_time + dt, int(np.ceil(-np.log10(dt))))
            obs_time += dt

            if record:
                self.stochastic_history.append({"time": obs_time, "expectations": self._empirical_moments(n), "stdevs": self._empirical_stdevs(n)})

                if round(obs_time, 3) in self.time_points:
                    self.full_stochastic_distributions.append(
                        {"time": obs_time, "populations": n}
                    )

        self.avN = n.mean()
        return n


    #######################################################################
    ###                            Plotting                             ###
    #######################################################################

    def to_dataframes(self):
        """Return (dme_df, stoch_df).  Each row is one saved time step;
        expectation keys become columns.  dme_df also carries the effective
        and target forces as eff_a1..eff_a4 / target_a1..target_a4."""

        def expand(history, with_forces=False):
            rows = []
            for rec in history:
                row = {"time": rec["time"], **rec["expectations"]}
                if with_forces:
                    for i in range(4):
                        row[f"eff_a{i + 1}"] = rec["effective_forces"][i]
                        row[f"target_a{i + 1}"] = rec["target_forces"][i]
                rows.append(row)
            return pd.DataFrame(rows)

        return expand(self.dme_history, True), expand(self.stochastic_history, False)

    def plot_moments(self, keys=("n1", "n2", "n3", "logn"), ncols=2, figsize=None):
        """DME moments (dark line) over stochastic moments (green line), with ±1 stdev shading."""
        dme_df, stoch_df = self.to_dataframes()
        pretty = {
            "n1": r"$\langle n \rangle$",
            "n2": r"$\langle n^2 \rangle/2$",
            "n3": r"$\langle n^3 \rangle/3$",
            "logn": r"$\langle \log n \rangle$",
        }
        scale = {"n1": 1.0, "n2": 1 / 2, "n3": 1 / 3, "logn": 1.0}

        have_stoch = bool(self.stochastic_history)
        if have_stoch:
            t_stoch = np.array([rec["time"] for rec in self.stochastic_history])
            expectations = np.array([rec["expectations"] for rec in self.stochastic_history])
            stdevs = np.array([rec["stdevs"] for rec in self.stochastic_history])

        keys = list(keys)
        nrows = int(np.ceil(len(keys) / ncols))
        fig, axes = plt.subplots(
            nrows, ncols, squeeze=False,
            figsize=figsize or (4 * ncols, 2.5 * nrows),
        )
        plt.rcParams['font.size'] = 14

        for ax, key in zip(axes.flat, keys):
            if have_stoch and key in expectations[0]:
                stoch_mean = scale[key] * np.array([rec[key] for rec in expectations])
                stoch_std = scale[key] * np.array([rec[key] for rec in stdevs])

                ax.plot(
                    t_stoch, stoch_mean, "-", lw=2.5,
                    color="#66c2a5", label="stochastic mean",
                )
                ax.fill_between(
                    t_stoch, stoch_mean - stoch_std, stoch_mean + stoch_std,
                    color="#66c2a5", alpha=0.2, label="±1 stdev",
                )

            if key in dme_df:
                ax.plot(
                    dme_df["time"], scale[key] * dme_df[key], ":",
                    lw=2, color="#4c4c4c", label="DME",
                )

            ax.set(xlabel="time", ylabel=pretty.get(key, key))
            ax.tick_params(axis="both", labelsize=10)

        for ax in axes.flat[len(keys):]:
            ax.axis("off")

        # Gather unique legend entries across all subplots.
        handles, labels = [], []
        for ax in axes.flat:
            ax_handles, ax_labels = ax.get_legend_handles_labels()
            for handle, label in zip(ax_handles, ax_labels):
                if label not in labels:
                    handles.append(handle)
                    labels.append(label)

        if handles:
            fig.legend(
                handles, labels,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.03),
                ncol=len(labels),
                frameon=False,
            )

        fig.tight_layout(rect=(0, 0.08, 1, 1))
        return fig

    def plot_moments_combined(self, keys=("n1", "n2", "n3", "logn"), figsize=(6, 4.5)):
        """All moments in one figure (log-log). Stochastic mean (solid, ±1 stdev shaded)
        and DME (dotted) share a colour per observable; each curve is labelled by its function."""
        from matplotlib.lines import Line2D

        dme_df, stoch_df = self.to_dataframes()
        func_label = {
            "n1": r"$n$",
            "n2": r"$n^2/2$",
            "n3": r"$n^3/3$",
            "logn": r"$\log n$",
        }
        scale = {"n1": 1.0, "n2": 1 / 2, "n3": 1 / 3, "logn": 1.0}
        colors = {"n1": "black", "n2": "black", "n3": "black", "logn": "black"}

        have_stoch = bool(self.stochastic_history)
        if have_stoch:
            t_stoch = np.array([rec["time"] for rec in self.stochastic_history])
            expectations = [rec["expectations"] for rec in self.stochastic_history]
            stdevs = [rec["stdevs"] for rec in self.stochastic_history]

        fig, ax = plt.subplots(figsize=figsize)

        for key in keys:
            c = colors.get(key, None)
            s = scale.get(key, 1.0)
            label_x = label_y = None

            # Stochastic mean ± 1 stdev
            if have_stoch and key in expectations[0]:
                mean = s * np.array([rec[key] for rec in expectations], dtype=float)
                std = s * np.array([rec[key] for rec in stdevs], dtype=float)
                lower = mean - std
                lower = np.where(lower > 0, lower, np.nan)  # log axis: drop non-positive bounds
                ax.plot(t_stoch, mean, "-", lw=2.5, color=c)
                ax.fill_between(t_stoch, lower, mean + std, color=c, alpha=0.2, lw=0)
                label_x, label_y = t_stoch[-1], mean[-1]

            # DME
            if key in dme_df:
                dme_y = s * dme_df[key].to_numpy(dtype=float)
                ax.plot(dme_df["time"], dme_y, ":", lw=2, color=c if c else "#4c4c4c")
                if label_x is None:
                    label_x, label_y = dme_df["time"].iloc[-1], dme_df[key].iloc[-1]

            # Function label just above the right end of the curve
            if label_x is not None and np.isfinite(label_y) and label_y > 0:
                ax.annotate(func_label.get(key, key), xy=(label_x, label_y),
                            xytext=(0, 6), textcoords="offset points",
                            ha="right", va="bottom", color=c, fontsize=12)

        #ax.set_xscale("log")
        ax.set_yscale("log", nonpositive="mask")
        ax.set(xlabel="time", ylabel="moments of n")

        # Style legend (colour is identified by the in-plot labels)
        handles = [Line2D([], [], color="0.3", lw=2.5, ls="-", label="stochastic mean"),
                   Line2D([], [], color="0.3", lw=2, ls=":", label="DME"),
                   plt.Rectangle((0, 0), 1, 1, color="0.3", alpha=0.2, label="±1 stdev")]
        ax.legend(handles=handles, frameon=False)

        fig.tight_layout()
        return fig

    def plot_forces(self, figsize=None):
        """DME effective (solid) and target (dotted) forces over time, one panel per force."""
        dme_df, _ = self.to_dataframes()
        colors = plt.get_cmap("Set2").colors[:4]
        labels = [
            r"$a_1$ (n)", r"$a_2$ ($n^2/2$)",
            r"$a_3$ ($n^3/3$)", r"$a_4$ ($\log n$)",
        ]

        fig, axes = plt.subplots(2, 2, figsize=figsize or (8, 5))
        plt.rcParams['font.size'] = 14

        for i, ax in enumerate(axes.flat):
            ax.plot(
                dme_df["time"], dme_df[f"eff_a{i + 1}"],
                "-", color=colors[i], lw=2,
            )
            ax.plot(
                dme_df["time"], dme_df[f"target_a{i + 1}"],
                ":", color=colors[i], lw=2,
            )
            ax.set(xlabel="time", ylabel=labels[i])
            ax.tick_params(axis="both", labelsize=10)

        # Black proxy lines show line style, independent of each force's color.
        legend_handles = [
            Line2D([0], [0], color="black", lw=2, linestyle="-", label="effective"),
            Line2D([0], [0], color="black", lw=2, linestyle=":", label="target"),
        ]
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.03),
            ncol=2,
            frameon=False,
        )

        fig.tight_layout(rect=(0, 0.08, 1, 1))
        return fig

    def _maxent_pdf(self, n, forces):
        """Normalized MaxEnt density p(n) for a force vector, using the same
        n = e^x normalizer as compute_expectations."""
        a1, a2, a3, a4 = forces
        k = 2.0 / self.sigma ** 2
        x = np.linspace(self.xlo, self.xhi, self.ngrid);
        ex = np.exp(x)
        G = k * (a1 * ex + a2 * ex ** 2 / 2 + a3 * ex ** 3 / 3 + a4 * x)
        logZ = np.log(np.trapezoid(np.exp(G - G.max()), x)) + G.max()
        n = np.asarray(n, float)
        logp = -np.log(n) + k * (a1 * n + a2 * n ** 2 / 2 + a3 * n ** 3 / 3 + a4 * np.log(n)) - logZ
        return np.exp(logp)

    def plot_distributions(self, bins=50, npdf=500, figsize=None, t0=None):
        """Stochastic histograms (bars) overlaid with the DME MaxEnt p(n) (lines).
        Each saved time gets one colour; the p(n) from that time's effective forces
        is drawn on top in the same colour. Colours are log-scaled in time via
        log(1 + t/t0), so t = 0 is allowed and early times are spread apart.
        t0 defaults to the smallest nonzero saved time."""
        dists = self.full_stochastic_distributions
        plt.rcParams['font.size'] = 14

        # x-range and shared bins come from the stochastic populations
        allpops = np.concatenate([np.asarray(d["populations"], float) for d in dists])
        lo, hi = allpops.min() * 0.99, allpops.max() * 1.01
        edges = np.linspace(lo, hi, bins + 1)
        n_grid = np.linspace(max(lo, 1e-9), hi, npdf)

        # log-scaled colour: s(t) = log(1 + t/t0), normalised to [0, 1]
        times = np.array([d["time"] for d in dists], float)
        if t0 is None:
            pos = times[times > 0]
            t0 = pos.min() if pos.size else 1.0
        s = np.log1p(times / t0)
        smin, smax = s.min(), s.max()
        cmap = plt.get_cmap("viridis")
        color_for = lambda t: cmap((np.log1p(t / t0) - smin) / (smax - smin)
                                   if smax > smin else 0.5)

        fig, ax = plt.subplots(figsize=figsize or (8, 2.5))
        for d in dists:
            t = d["time"]
            c = color_for(t)
            ax.hist(np.asarray(d["populations"], float), bins=edges,
                    density=True, color=c, alpha=0.3, edgecolor='gray')
            rec = min(self.dme_history, key=lambda r: abs(r["time"] - t))  # DME forces at this time
            ax.plot(n_grid, self._maxent_pdf(n_grid, rec["effective_forces"]),
                    "-", color=c, lw=2.5, label=f"t = {t:.3g}")

        ax.set(xlabel="n", ylabel="pdf", title="Comparison of distributions")
        ax.set_xlim(lo, hi)
        ax.tick_params(axis="both", labelsize=10)

        # Place the legend outside the plot area to the right
        ax.legend(
            frameon=True,
            loc="center left",
            bbox_to_anchor=(1.01, 0.5)  # Adjust the position as needed
        )

        # Adjust the layout to prevent clipping of the legend
        fig.tight_layout(rect=[0, 0, 0.9, 1])  # Adjust the right margin as needed
        return fig


    #######################################################################
    ###                    null-directions analysis                     ###
    #######################################################################
    def _parts_from_history(self, effective_forces, target_forces, expectations):
        """
        Calculate DME update components using quantities stored in dme_history.

        Unlike _dme_parts, this method does not recompute target_forces or
        expectations. This makes it suitable for analysing the recorded history.
        """
        effective_forces = np.asarray(effective_forces, dtype=float)
        target_forces = np.asarray(target_forces, dtype=float)

        force_difference = target_forces - effective_forces

        covariance = np.asarray(self.fillC(expectations), dtype=float)
        B_matrix = np.asarray(self.fillB(expectations), dtype=float)

        (
            scale,
            left,
            singular_values,
            resolved,
            unresolved,
        ) = self._split(covariance, self.rcond)

        scaled_difference = (B_matrix @ force_difference) / scale

        n_forces = effective_forces.size
        covariance_update = np.zeros(n_forces)

        rank = resolved.shape[1]

        if rank > 0:
            covariance_update = (
                                        resolved
                                        @ ((left.T @ scaled_difference) / singular_values[:rank])
                                ) / scale

        null_update = (
                              unresolved
                              @ (unresolved.T @ (scale * force_difference))
                      ) / scale

        rhs = covariance_update + self.null_rate * null_update

        if singular_values.size > 0 and singular_values[0] > 0.0:
            singular_value_ratios = (
                    singular_values / singular_values[0]
            )
        else:
            singular_value_ratios = np.zeros_like(singular_values)

        return {
            "scale": scale,
            "covariance_update": covariance_update,
            "null_update": null_update,
            "rhs": rhs,
            "force_difference": force_difference,
            "singular_values": singular_values,
            "singular_value_ratios": singular_value_ratios,
            "rank": rank,
            "resolved_directions": resolved,
            "unresolved_directions": unresolved,
        }

    def null_directions_analysis(self, t=1.0, nt=10):
        """
        Analyse resolved and unresolved directions at recorded history times.

        `t` is elapsed time from the first entry in dme_history. Each requested
        evaluation time must match a recorded history time.
        """
        history = sorted(self.dme_history, key=lambda entry: entry["time"])
        history_times = np.asarray(
            [entry["time"] for entry in history],
            dtype=float,
        )

        evaluation_times = np.linspace(0.0, t, nt)
        history_origin = history_times[0]

        analyses = []

        for evaluation_time in evaluation_times:
            recorded_time = history_origin + evaluation_time

            # Match the requested time to a recorded history entry.
            matches = np.flatnonzero(
                np.isclose(
                    history_times,
                    recorded_time,
                    rtol=1e-10,
                    atol=1e-12,
                )
            )
            if len(matches) != 1:
                raise ValueError(
                    f"Expected one history entry at time {recorded_time}, "
                    f"found {len(matches)}."
                )

            entry = history[matches[0]]

            # Use the recorded values; do not recompute forces or expectations.
            result = self._parts_from_history(
                effective_forces=entry["effective_forces"],
                target_forces=entry["target_forces"],
                expectations=entry["expectations"],
            )

            result["time"] = entry["time"]
            result["elapsed_time"] = evaluation_time
            result["effective_forces"] = np.asarray(
                entry["effective_forces"], dtype=float
            )
            result["target_forces"] = np.asarray(
                entry["target_forces"], dtype=float
            )
            result["resolved_update_norm"] = np.linalg.norm(
                result["covariance_update"]
            )
            result["unresolved_update_norm"] = np.linalg.norm(
                 result["null_update"]
            )
            result["rhs_norm"] = np.linalg.norm(result["rhs"])

            analyses.append(result)

        return {
            "times": evaluation_times,
            "analyses": analyses,
        }