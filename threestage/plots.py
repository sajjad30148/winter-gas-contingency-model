"""
Standard figures for any fitted stage model.

Every figure only uses the model's `expected_response` and `draws`, so a
model plugged in by the user gets the same figures without extra code.

1. <stage>_posteriors.png   histogram of each parameter's posterior
2. <stage>_effect.png       posterior mean and 90% interval of the expected
                            response against one covariate, one line per
                            unit size group (s = 0, 1) where s is a covariate,
                            other covariates held at 0 (their mean when
                            standardized)
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESPONSE_LABELS = {
    "stage1": r"$p_t$: P(event starts in hour $t$)",
    "stage2a": r"$\pi(\mathbf{x})$: P(partial derating | event)",
    "stage2b": r"$\mu(\mathbf{x})$: mean NAC$_\mathrm{norm}$ of a partial derating",
    "stage3_outage": r"$\mathbb{E}[\tau_\mathrm{out}]$ (hours)",
    "stage3_derate": r"$\mathbb{E}[\tau_\mathrm{der}]$ (hours)",
}
COVARIATE_LABELS = {"CEI": "Cold exposure index CEI (standardized)",
                    "D": "Electricity demand D (standardized)",
                    "Delta_cap": r"Capacity loss $\Delta_\mathrm{cap}$",
                    "s": "Unit size group s"}
SIZE_LABELS = {0: "s = 0 (< 100 MW)", 1: "s = 1 (>= 100 MW)"}


def plot_posteriors(model, path):
    """One histogram per parameter."""
    names = list(model.draws)
    fig, axes = plt.subplots(1, len(names), figsize=(3.0 * len(names), 2.6), squeeze=False)
    for ax, name in zip(axes[0], names):
        v = np.asarray(model.draws[name])
        ax.hist(v, bins=50, color="#4C72B0", alpha=0.8)
        ax.axvline(v.mean(), color="k", lw=1)
        ax.set_title(name, fontsize=10)
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_effect(stage, model, table, response, path):
    """Expected response against the first continuous covariate, by size group."""
    covs = model.covariates
    continuous = [c for c in covs if c != "s"]
    groups = [0, 1] if "s" in covs else [None]
    fig, ax = plt.subplots(figsize=(6, 4))

    if not continuous:
        # Only the size group is a covariate (e.g. full-outage duration):
        # show the posterior of the expected response for each group.
        for k, g in enumerate(groups):
            X = np.array([[g]], dtype=float)
            r = model.expected_response(X)[:, 0]
            lo, hi = np.quantile(r, [0.05, 0.95])
            ax.errorbar(k, r.mean(), yerr=[[r.mean() - lo], [hi - r.mean()]],
                        fmt="o", capsize=6, color="#C44E52")
            if g is not None:
                obs = table.loc[table["s"] == g, response]
                ax.scatter(np.full(len(obs), k + 0.15), obs, s=8, alpha=0.4, color="gray",
                           label="observed" if k == 0 else None)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([SIZE_LABELS.get(g, "all") for g in groups])
        ax.set_title("Posterior mean and 90% credible interval", fontsize=9)
        ax.legend(frameon=False, fontsize=9)
    else:
        x_name = continuous[0]
        grid = np.linspace(table[x_name].min(), table[x_name].max(), 100)
        for g, color in zip(groups, ["#4C72B0", "#C44E52"]):
            X = np.zeros((len(grid), len(covs)))
            X[:, covs.index(x_name)] = grid
            if g is not None:
                X[:, covs.index("s")] = g
            r = model.expected_response(X)
            ax.plot(grid, r.mean(0), color=color, label=SIZE_LABELS.get(g, "posterior mean"))
            ax.fill_between(grid, *np.quantile(r, [0.05, 0.95], axis=0), color=color, alpha=0.2)
            if stage in ("stage2b", "stage3_derate"):
                rows = table if g is None else table[table["s"] == g]
                ax.scatter(rows[x_name], rows[response], s=10, alpha=0.5, color=color)
        ax.set_xlabel(COVARIATE_LABELS.get(x_name, x_name))
        title = "Line: posterior mean; shading: 90% credible interval"
        if continuous[1:]:
            title += "\nHeld at 0: " + ", ".join(continuous[1:])
        ax.set_title(title, fontsize=9)
        ax.legend(frameon=False, fontsize=9)

    if response == "tau":
        ax.set_yscale("log")              # durations are right-skewed

    ax.set_ylabel(RESPONSE_LABELS.get(stage, response))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
