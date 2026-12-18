"""
Base classes shared by every stage model.

Two levels:

StageModel
    The minimal interface the pipeline needs from ANY model. A user-written model
    only has to provide these methods; it does not have to
    be Bayesian or use NumPyro.

BayesianRegression(StageModel)
    A helper for regression models fitted with NumPyro's No-U-Turn Sampler
    (NUTS), as in the dissertation. A subclass only writes `numpyro_model`
    (the likelihood and priors) and `expected_response` (the conditional
    mean used for plots). Fitting, posterior summaries and saving are shared.

Notation follows Chapter 4 of the dissertation:
    X      covariate matrix, one row per observation (hour or event)
    y      response (E_t, Z_i, NAC_norm, or tau)
    draws  posterior samples, a dict {parameter name: array of shape (S,)}
"""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.diagnostics import summary as numpyro_summary
from numpyro.infer import MCMC, NUTS


# ---------------------------------------------------------------------------
# Priors written in the config as ["normal", mean, sd] or ["half_normal", scale]
# ---------------------------------------------------------------------------
def make_prior(spec):
    """Turn a prior given in the config into a NumPyro distribution.

    Supported forms (the second number of "normal" is the standard deviation):
        ["normal", mean, sd]
        ["half_normal", scale]
        ["exponential", rate]
        ["gamma", concentration, rate]
    """
    kind = spec[0].lower()
    if kind == "normal":
        return dist.Normal(float(spec[1]), float(spec[2]))
    if kind == "half_normal":
        return dist.HalfNormal(float(spec[1]))
    if kind == "exponential":
        return dist.Exponential(float(spec[1]))
    if kind == "gamma":
        return dist.Gamma(float(spec[1]), float(spec[2]))
    raise ValueError(f"Unknown prior type '{spec[0]}' in {spec}")


class StageModel:
    """Interface every stage model must provide.

    Parameters
    ----------
    covariates : list of str
        Names of the covariate columns, in order (e.g. ["CEI", "D", "s"]).
    priors : dict
        Prior specification from the config (meaning depends on the model).
    symbol : str
        Parameter symbol used in the dissertation for this stage
        (beta for Stage 1, gamma for 2a, delta for 2b, theta_out / theta_der for 3).
    options : dict
        Any extra model-specific settings from the config.
    """

    registry_name = "base"

    def __init__(self, covariates, priors=None, symbol="b", **options):
        self.covariates = list(covariates)
        self.priors = priors or {}
        self.symbol = symbol
        self.options = options
        self.draws = None          # filled by fit()

    # -- methods a custom model must implement ------------------------------
    def fit(self, X, y, mcmc_settings, seed):
        """Estimate the model from covariates X (n x k) and response y (n,)."""
        raise NotImplementedError

    def expected_response(self, X):
        """Posterior draws of the conditional mean of the response.

        Returns an array of shape (S, n): one row per posterior draw,
        one column per row of X. For Stage 1 this is p_t, for Stage 2a
        pi(x), for Stage 2b mu(x), and for Stage 3 E[tau].
        """
        raise NotImplementedError

    def sample_response(self, X, seed):
        """Draw one simulated response per posterior draw: shape (S, n)."""
        raise NotImplementedError

    # -- optional methods with sensible defaults ----------------------------
    def parameter_summary(self):
        """Table of posterior mean, sd and 90% credible interval."""
        rows = []
        for name, values in self.draws.items():
            v = np.asarray(values)
            rows.append(dict(parameter=name, mean=v.mean(), sd=v.std(),
                             q05=np.quantile(v, 0.05), q50=np.median(v),
                             q95=np.quantile(v, 0.95)))
        return pd.DataFrame(rows)

    def draws_table(self):
        """Posterior draws as a DataFrame (one column per parameter)."""
        return pd.DataFrame({k: np.asarray(v) for k, v in self.draws.items()})


class BayesianRegression(StageModel):
    """Shared machinery for regressions fitted with NumPyro NUTS.

    Parameter names follow the dissertation:
        <symbol>_0            intercept         (e.g. beta_0)
        <symbol>_<covariate>  slope of a covariate (e.g. beta_CEI, gamma_s)
        sigma_<name>          residual standard deviation, where used
    """

    def intercept_name(self):
        return f"{self.symbol}_0"

    def slope_names(self):
        return [f"{self.symbol}_{c}" for c in self.covariates]

    # -- written by each subclass -------------------------------------------
    def numpyro_model(self, X, y=None):
        """Priors + likelihood, written with numpyro.sample statements."""
        raise NotImplementedError

    # -- shared helpers -----------------------------------------------------
    def sample_intercept_and_slopes(self):
        """Sample the intercept and one slope per covariate from their priors.

        Priors come from the config keys "intercept" and "slopes".
        A covariate-specific slope prior can be given as "slope_<covariate>".
        """
        intercept = numpyro.sample(self.intercept_name(),
                                   make_prior(self.priors["intercept"]))
        slopes = []
        for cov, name in zip(self.covariates, self.slope_names()):
            spec = self.priors.get(f"slope_{cov}", self.priors["slopes"])
            slopes.append(numpyro.sample(name, make_prior(spec)))
        return intercept, slopes

    def linear_predictor_from_draws(self, X):
        """eta = intercept + sum_j slope_j * x_j for every posterior draw: (S, n)."""
        X = np.asarray(X, dtype=float).reshape(-1, len(self.covariates))
        eta = np.asarray(self.draws[self.intercept_name()])[:, None]
        for j, name in enumerate(self.slope_names()):
            eta = eta + np.asarray(self.draws[name])[:, None] * X[None, :, j]
        return eta

    def fit(self, X, y, mcmc_settings, seed):
        """Run NUTS and keep the posterior draws (chains pooled)."""
        X = jnp.asarray(np.asarray(X, dtype=float).reshape(-1, len(self.covariates)))
        y = jnp.asarray(np.asarray(y, dtype=float))
        kernel = NUTS(self.numpyro_model,
                      target_accept_prob=mcmc_settings.get("target_accept_prob", 0.95))
        mcmc = MCMC(kernel,
                    num_warmup=mcmc_settings.get("num_warmup", 1000),
                    num_samples=mcmc_settings.get("num_samples", 2000),
                    num_chains=mcmc_settings.get("num_chains", 2),
                    chain_method="sequential",
                    progress_bar=mcmc_settings.get("progress_bar", False))
        mcmc.run(jax.random.PRNGKey(seed), X, y)
        self._by_chain = mcmc.get_samples(group_by_chain=True)
        samples = mcmc.get_samples()
        # Keep the dissertation's order: intercept, slopes, then anything else (sigma)
        first = [self.intercept_name()] + self.slope_names()
        order = first + sorted(k for k in samples if k not in first)
        self.draws = {k: np.asarray(samples[k]) for k in order}
        return self

    def parameter_summary(self):
        """Posterior mean, sd, 90% interval, plus convergence checks (R-hat, ESS)."""
        table = super().parameter_summary()
        diag = numpyro_summary({k: np.asarray(v) for k, v in self._by_chain.items()},
                               group_by_chain=True)
        table["r_hat"] = [float(diag[p]["r_hat"]) for p in table.parameter]
        table["ess"] = [float(diag[p]["n_eff"]) for p in table.parameter]
        return table
