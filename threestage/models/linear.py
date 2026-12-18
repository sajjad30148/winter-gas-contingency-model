"""
Bayesian linear regression with a normal likelihood (Stage 2b).

Dissertation Eqs. s2_normal and s2_linear_specific, fitted on partial
deratings only (Z_i = 1):

    NAC_norm_i | Z_i = 1, x_i ~ Normal(mu_i, sigma_NAC^2)
    mu_i = delta_0 + delta_CEI CEI_i + delta_D D_i + delta_s s_i

When outcomes are SIMULATED, values are restricted to [lower, upper]
(default [0.01, 0.99]) by moving values beyond a bound to that bound
(a censored normal, dissertation Section "Distribution of the Capacity
Outcome"). Fitting is not affected, because every observed partial
derating lies strictly inside the interval.
"""

import numpy as np
import numpyro
import numpyro.distributions as dist

from ..registry import register_model
from .base import BayesianRegression, make_prior


@register_model("bayesian_linear_normal")
class BayesianLinearNormal(BayesianRegression):
    """Normal likelihood with an identity link and residual sd sigma_<name>."""

    def sigma_name(self):
        # e.g. "sigma_NAC"; set "sigma_label" in the config to change it
        return f"sigma_{self.options.get('sigma_label', 'NAC')}"

    def numpyro_model(self, X, y=None):
        intercept, slopes = self.sample_intercept_and_slopes()
        mu = intercept + sum(slopes[j] * X[:, j] for j in range(len(slopes)))
        sigma = numpyro.sample(self.sigma_name(), make_prior(self.priors["sigma"]))
        numpyro.sample("obs", dist.Normal(mu, sigma), obs=y)

    def expected_response(self, X):
        """Conditional mean mu(x) for each draw: (S, n)."""
        return self.linear_predictor_from_draws(X)

    def sample_response(self, X, seed):
        """Simulated NAC_norm values, clipped to the bounds from the config."""
        rng = np.random.default_rng(seed)
        mu = self.expected_response(X)
        sigma = np.asarray(self.draws[self.sigma_name()])[:, None]
        lower, upper = self.options.get("bounds", [0.01, 0.99])
        return np.clip(mu + sigma * rng.standard_normal(mu.shape), lower, upper)
