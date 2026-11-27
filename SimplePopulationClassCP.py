import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import mpmath as mp
import seaborn as sns

class SimplePopulation:

    def __init__(self, old_params, new_params, sigma=1, perturbation_rate=0, d2_amplitude=0, time_points=[], xlo=-40, xhi=40, ngrid=20001):
        # --- inputs --------------------------------------------------------------
        self.old_params = old_params      # dict: r, T, Kc, m, phi1, phi2, S
        self.new_params = new_params      # dict: same keys, perturbed values
        self.sigma = sigma
        self.perturbation_rate = perturbation_rate
        self.d2_amplitude = d2_amplitude

        self.time_points = time_points    # At what times do we want to plot results?
        self.rcond = 1e-06                # Threshold value below which singular values are considered zero
        self.null_rate = 1.0              # Relaxation rate in unresolved directions of C

        # Some parameters for computation of expectations
        self.xlo = xlo
        self.xhi = xhi
        self.ngrid = ngrid
        self.mp_dps = 15

        # --- histories: one record (dict) per saved time step --------------------------------------
        self.dme_history = []             # keys: time, effective_forces, target_forces, expectations
        self.stochastic_history = []      # keys: time, expectations, stdevs
        self.full_stochastic_distributions = [] # to save the full stochastic distributions at a few time points

        # --- current state at t = 0 --------------------------------------------
        self.time = 0.01
        self.avN = self.equilibrium_avN()  # current mean abundance <n>
        self.effective_forces = self.forces(old_params)
        self.target_forces = self.forces(self.params_at(self.time))
        self.expectations = self.compute_expectations(self.effective_forces)
        self.B_matrix = self.fillB(self.expectations)
        self.C_matrix = self.fillC(self.expectations)

    def params_at(self, abs_time):
        """new_params with the time-dependent Kc at absolute time abs_time."""
        p = self.new_params.copy()
        p["d2"] = self.new_params["d2"] + self.d2_amplitude * np.sin(self.perturbation_rate * abs_time)
        return p

    def equilibrium_avN(self, ntraj=100000, dt=0.001, chunk=0.05, tol=1e-6, max_chunks=500):
        """
        Estimates the equilibrium mean abundance corresponding to the initial parameter values.
        It runs stochastic simulation until the mean abundance stops converges.
        """
        rng = np.random.default_rng()
        n0 = rng.uniform(1.0, 100.0, size=ntraj) # sample random initial populations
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
        r, d1, d2, m = p["r"], p["d1"], p["d2"], p["m"]

        if avN is None:
            n = self.avN
        else:
            n = avN

        return [
            r - d2 * n,
            d1,
            m
        ]

    @staticmethod
    def _G(r, lam, m, k):
        """Unnormalized moment G(k) = int n^k w(n) dn (your G[r, lam, m][k])."""
        z = r ** 2 / lam
        a1, a2 = k / 2 + m, (1 + k) / 2 + m
        return 0.5 * lam ** ((-1 - k - 2 * m) / 2) * (
                mp.sqrt(lam) * mp.gamma(a1) * mp.hyp1f1(a1, 0.5, z)
                + 2 * r * mp.gamma(a2) * mp.hyp1f1(a2, 1.5, z)
        )

    @staticmethod
    def _dF(a, b, z, order):
        """Derivative of 1F1(a; b; z) with respect to its first parameter a."""
        return mp.diff(lambda t: mp.hyp1f1(t, b, z), a, order)

    @staticmethod
    def _H(r, lam, m, k, j):
        """Unnormalized <n^k log(n)^j>: (k, j) = (0, 0), or j = 1, 2 with any integer k."""
        z = r**2 / lam
        a1, a2 = k / 2 + m, (1 + k) / 2 + m
        sl, L = mp.sqrt(lam), mp.log(lam)
        g1, g2 = mp.gamma(a1), mp.gamma(a2)
        F1, F2 = mp.hyp1f1(a1, 0.5, z), mp.hyp1f1(a2, 1.5, z)
        pref = lam**((-1 - k - 2*m) / 2)
        dF = SimplePopulation._dF

        if j == 0 and k == 0:
            return SimplePopulation._G(r, lam, m, 0)

        if j == 1:
            d1F1, d1F2 = dF(a1, 0.5, z, 1), dF(a2, 1.5, z, 1)
            return 0.25 * pref * (
                sl * g1 * F1 * (-L + mp.psi(0, a1))
                + 2 * r * g2 * F2 * (-L + mp.psi(0, a2))
                + sl * g1 * d1F1
                + 2 * r * g2 * d1F2
            )

        if j == 2:
            d1F1, d1F2 = dF(a1, 0.5, z, 1), dF(a2, 1.5, z, 1)
            d2F1, d2F2 = dF(a1, 0.5, z, 2), dF(a2, 1.5, z, 2)
            return 0.125 * pref * (
                sl * g1 * F1 * ((L - mp.psi(0, a1))**2 + mp.psi(1, a1))
                + 2 * r * g2 * F2 * ((L - mp.psi(0, a2))**2 + mp.psi(1, a2))
                + 2 * sl * g1 * (-L + mp.psi(0, a1)) * d1F1
                + sl * g1 * d2F1
                + 2 * r * g2 * (2 * (-L + mp.psi(0, a2)) * d1F2 + d2F2)
            )

        raise ValueError(f"H({k}, {j}) is not defined")

    def compute_expectations(self, effective_forces):
        """
        effective_forces = (a1, a2, a3)  [= (r, lambda, m)]
        Returns a dict of normalized averages <n^k log(n)^j> with keys:
            n, n2, n3, n4, 1/n, logn, log2n, nlogn, n2logn
        """
        a1, a2, a3 = effective_forces

        with mp.workdps(self.mp_dps):
            a1, a2, a3 = mp.mpf(a1), mp.mpf(a2), mp.mpf(a3)

            g0 = self._G(a1, a2, a3, 0)

            if abs(g0) < 1e-10:
                raise ValueError("g0 is zero")
            g = lambda k: self._G(a1, a2, a3, k) / g0
            h = lambda k, j: self._H(a1, a2, a3, k, j) / g0  # H(0,0) = g0

            return {
                "n":      float(g(1)),
                "n2":     float(g(2)),
                "n3":     float(g(3)),
                "n4":     float(g(4)),
                "1/n":    float(g(-1)),
                "logn":   float(h(0, 1)),
                "log2n":  float(h(0, 2)),
                "nlogn":  float(h(1, 1)),
                "n2logn": float(h(2, 1)),
            }


    def _sample_from_maxent(self, forces, n_samples, rng):
        """
        Function that samples from the MaxEnt density with forces [a1, a2, a3].
        """
        a1, a2, a3 = forces
        force_scale = 2.0 / self.sigma ** 2
        x = np.linspace(self.xlo, self.xhi, self.ngrid)
        ex = np.exp(x)
        G = force_scale * (a1 * ex - a2 * ex ** 2 / 2 + a3 * x)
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
        e = {f"n{j}": np.mean(n ** j) for j in range(2, 3)}
        e["n"] = np.mean(n)
        nl = n[n > 0]
        ln = np.log(nl)
        e["logn"] = np.mean(ln)
        return e


    @staticmethod
    def _empirical_stdevs(n):
        """
        Computes the empirical standard deviations of the moments given a set of abundances.
        """
        e = {f"n{j}": np.std(n ** j) for j in range(2, 3)}
        e["n"] = np.std(n)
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
        n1, n2, n3 = e["n"], e["n2"], e["n3"]
        return np.array([
            [n1, -n2, 1.0],
            [-n2, n3, -n1],
            [1.0, -n1, e["1/n"]],
        ])

    def fillC(self, expectations):
        """C = (2/sigma^2) * Cov(A), with A = (n, -n^2/2, log n)"""
        e = expectations

        c12 = -0.5 * (e["n3"] - e["n"] * e["n2"])
        c13 = e["nlogn"] - e["n"] * e["logn"]
        c23 = -0.5 * (e["n2logn"] - e["n2"] * e["logn"])

        cov = np.array([
            [e["n2"] - e["n"] ** 2, c12, c13],
            [c12, 0.25 * (e["n4"] - e["n2"] ** 2), c23],
            [c13, c23, e["log2n"] - e["logn"] ** 2],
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
        target_params["d2"] = self.new_params["d2"] + self.d2_amplitude * np.sin(self.perturbation_rate * (self.time + t))

        target_forces = np.asarray(
            self.forces(self.params_at(self.time + t), expectations["n"]), dtype=float)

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
               atol=1e-7, null_rate=1.0):
        """
        Integrate the DME equations for all four effective forces.

        rcond sets the relative singular-value cutoff for the scaled covariance
        matrix. null_rate controls the update along unresolved directions.
        """
        self.rcond = float(rcond)
        self.null_rate = float(null_rate)

        initial_forces = np.asarray(self.effective_forces, dtype=float)
        evaluation_times = np.concatenate(([0.0], np.logspace(-3, np.log10(t), nt)))
        #evaluation_times = np.linspace(0.0, t, nt)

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
            target_forces = self.forces(self.params_at(self.time + time), expectations["n"])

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


    def runStochasticSimulations(self, dt, t, ntraj=20000, n0=None, params=None, record=True):
        rng = np.random.default_rng()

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
            a1, a2, a3 = self.forces(p, n.mean())

            mu = a1 * n - a2 * n ** 2 + a3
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
                    for i in range(3):
                        row[f"eff_a{i + 1}"] = rec["effective_forces"][i]
                        row[f"target_a{i + 1}"] = rec["target_forces"][i]
                rows.append(row)
            return pd.DataFrame(rows)

        return expand(self.dme_history, True), expand(self.stochastic_history, False)

    def plot_moments(self, keys=("n", "n2", "logn"), ncols=2, figsize=None):
        """DME moments (dark line) over stochastic moments (green line), with ±1 stdev shading."""
        dme_df, stoch_df = self.to_dataframes()
        pretty = {
            "n": r"$\langle n \rangle$",
            "n2": r"$\langle n^2 \rangle/2$",
            "logn": r"$\langle \log n \rangle$",
        }
        scale = {"n": 1.0, "n2": 1 / 2, "logn": 1.0}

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

    def plot_moments_combined(self, keys=("n", "n2", "logn"), figsize=(6, 4.5)):
        """All moments in one figure (log-log). Stochastic mean (solid, ±1 stdev shaded)
        and DME (dotted) share a colour per observable; each curve is labelled by its function."""
        from matplotlib.lines import Line2D

        dme_df, stoch_df = self.to_dataframes()
        func_label = {
            "n": r"$n$",
            "n2": r"$n^2/2$",
            "logn": r"$\log n$",
        }
        scale = {"n": 1.0, "n2": 1 / 2,  "logn": 1.0}
        #colors = {"n": "black", "n2": "black", "logn": "black"}

        have_stoch = bool(self.stochastic_history)
        if have_stoch:
            t_stoch = np.array([rec["time"] for rec in self.stochastic_history])
            expectations = [rec["expectations"] for rec in self.stochastic_history]
            stdevs = [rec["stdevs"] for rec in self.stochastic_history]

        fig, ax = plt.subplots(figsize=figsize)

        for key in keys:
            c = sns.color_palette("Paired")[0]
            s = scale.get(key, 1.0)
            label_x = label_y = None

            # Stochastic mean ± 1 stdev
            if have_stoch and key in expectations[0]:
                mean = s * np.array([rec[key] for rec in expectations], dtype=float)
                std = s * np.array([rec[key] for rec in stdevs], dtype=float)
                lower = mean - std
                lower = np.where(lower > 0, lower, np.nan)  # log axis: drop non-positive bounds
                ax.plot(t_stoch, mean, "-", lw=5, color=c)
                ax.fill_between(t_stoch, lower, mean + std, color=c, alpha=0.2, lw=0)
                label_x, label_y = t_stoch[-1], mean[-1]

            # DME
            if key in dme_df:
                dme_y = s * dme_df[key].to_numpy(dtype=float)
                ax.plot(dme_df["time"], dme_y, linestyle=(0, (1, 2)), lw=3, color="#4c4c4c")
                if label_x is None:
                    label_x, label_y = dme_df["time"].iloc[-1], dme_df[key].iloc[-1]

            # Function label just above the right end of the curve
            if label_x is not None and np.isfinite(label_y) and label_y > 0:
                ax.annotate(func_label.get(key, key), xy=(label_x, label_y),
                            xytext=(0, 6), textcoords="offset points",
                            ha="right", va="bottom", color="black", fontsize=16)

        #ax.set_xscale("log")
        ax.set_yscale("log", nonpositive="mask")
        ax.set_xlabel("time (t)", fontsize=16)
        #ax.set_ylabel("moments of n", fontsize=16)
        ax.tick_params(axis="both", labelsize=14)

        # Style legend (colour is identified by the in-plot labels)
        # handles = [Line2D([], [], color=c, lw=2.5, ls="-", label="stochastic mean"),
        #            Line2D([], [], color="#4c4c4c", lw=2, ls=":", label="DME solution"),
        #            plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.2, label="±1 stdev")]
        #ax.legend(handles=handles, frameon=False)

        fig.tight_layout()
        return fig

    def plot_forces(self, figsize=None):
        """DME effective (solid) and target (dotted) forces over time, one panel per force."""
        label_fs = 16
        tick_fs = 13
        legend_fs = 14

        dme_df, _ = self.to_dataframes()
        colors = plt.get_cmap("Set2").colors[:3]
        labels = [
            r"$\alpha_1$ (n)",
            r"$\alpha_2$ ($-n^2/2$)",
            r"$\alpha_3$ ($\log n$)",
        ]

        fig, axes = plt.subplots(2, 2, figsize=figsize or (8, 5))

        for i, ax in enumerate(axes.flat):
            if i < 3:
                ax.plot(
                    dme_df["time"], dme_df[f"eff_a{i + 1}"],
                    "-", color=colors[i], lw=2,
                )
                ax.plot(
                    dme_df["time"], dme_df[f"target_a{i + 1}"],
                    ":", color=colors[i], lw=2,
                )
                ax.set(xlabel="time", ylabel=labels[i])
                ax.set_xlabel("time", fontsize=label_fs)
                ax.set_ylabel(labels[i], fontsize=label_fs)
                ax.tick_params(axis="both", labelsize=tick_fs)

        # Black proxy lines show line style, independent of each force's color.
        legend_handles = [
            Line2D([0], [0], color="black", lw=2, linestyle="-", label="effective"),
            Line2D([0], [0], color="black", lw=2, linestyle=":", label="target"),
        ]
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
            ncol=2,
            frameon=False,
            fontsize=legend_fs
        )

        fig.tight_layout(rect=(0, 0.08, 1, 1))
        return fig

    def plot_forces_combined(self, figsize=(6, 4.5), log_scale=True):
        """DME effective (solid) and target (dotted) forces over time, stacked vertically."""
        label_fs = 16
        tick_fs = 14

        dme_df, _ = self.to_dataframes()
        colors = plt.get_cmap("Set2").colors[:3]
        # labels = [
        #     r"$\alpha_1$",
        #     r"$\alpha_2$",
        #     r"$\alpha_3$"
        # ]

        fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)

        for i, ax in enumerate(axes):
            ax.plot(
                dme_df["time"], dme_df[f"eff_a{i + 1}"],
                "-", color=colors[i], lw=4,
            )
            ax.plot(
                dme_df["time"], dme_df[f"target_a{i + 1}"],
                ":", color=colors[i], lw=4,
            )

            if log_scale:
                ax.set_xscale("log")
            #ax.set_ylabel(labels[i], fontsize=label_fs)
            ax.tick_params(axis="x", labelsize=tick_fs)
            ax.tick_params(axis="y", labelsize=12)

        axes[-1].set_xlabel("time (t)", fontsize=label_fs)

        # # Black proxy lines show line style, independent of each force's color.
        # legend_handles = [
        #     Line2D([0], [0], color="black", lw=2, linestyle="-", label="effective"),
        #     Line2D([0], [0], color="black", lw=2, linestyle=":", label="target"),
        # ]
        # fig.legend(
        #     handles=legend_handles,
        #     loc="lower center",
        #     bbox_to_anchor=(0.5, 0.01),
        #     ncol=2,
        #     frameon=False,
        #     fontsize=legend_fs,
        # )

        fig.tight_layout()
        return fig


    def _maxent_pdf(self, n, forces):
        """Normalized MaxEnt density p(n) for a force vector, using the same
        n = e^x normalizer as compute_expectations."""
        a1, a2, a3 = forces
        k = 2.0 / self.sigma ** 2
        x = np.linspace(self.xlo, self.xhi, self.ngrid);
        ex = np.exp(x)
        G = k * (a1 * ex - a2 * ex ** 2 / 2 + a3 * x)
        logZ = np.log(np.trapezoid(np.exp(G - G.max()), x)) + G.max()
        n = np.asarray(n, float)
        logp = -np.log(n) + k * (a1 * n - a2 * n ** 2 / 2 + a3 * np.log(n)) - logZ
        return np.exp(logp)

    def plot_distributions(self, bins=50, npdf=500, t0=None):
        """Stochastic histograms (bars) overlaid with the DME MaxEnt p(n) (lines).
        Each saved time gets one colour; the p(n) from that time's effective forces
        is drawn on top in the same colour. Colours are log-scaled in time via
        log(1 + t/t0), so t = 0 is allowed and early times are spread apart.
        t0 defaults to the smallest nonzero saved time."""
        dists = self.full_stochastic_distributions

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

        fig, ax = plt.subplots(figsize=(6, 4.5))
        for d in dists:
            t = d["time"]
            c = color_for(t)
            ax.hist(np.asarray(d["populations"], float), bins=edges,
                    density=True, color=c, alpha=0.3, edgecolor='gray')
            rec = min(self.dme_history, key=lambda r: abs(r["time"] - t))  # DME forces at this time
            ax.plot(n_grid, self._maxent_pdf(n_grid, rec["effective_forces"]),
                    "-", color=c, lw=2.5, label=f"t = {t:.3g}")

        ax.set_xlabel("n", fontsize=16)
        #ax.set_ylabel("pdf", fontsize=16)
        ax.set_xlim(lo, hi)

        # Place the legend outside the plot area to the right
        ax.legend(
            frameon=False,
            loc="upper right",
            fontsize=15
        )

        # Adjust the layout to prevent clipping of the legend
        fig.tight_layout()  # Adjust the right margin as needed
        return fig