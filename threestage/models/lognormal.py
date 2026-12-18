"""
Bayesian lognormal regression (Stage 3, event duration tau in hours).

Full outages (dissertation Eq. fw_s3_out), fitted on Z_i = 0:
    log(tau_out_i) | s_i ~ Normal(theta_out_0 + theta_out_s s_i, sigma_out^2)

Partial deratings (dissertation Eq. fw_s3_der), fitted on Z_i = 1:
    log(tau_der_i) | Delta_cap_i, s_i
        ~ Normal(theta_der_0 + theta_der_Delta_cap Delta_cap_i + theta_der_s s_i,
                 sigma_der^2)
    with capacity loss Delta_cap_i = 1 - NAC_norm_i.

(The dissertation writes theta_1^der for the Delta_cap slope; here it is named
after its covariate, theta_der_Delta_cap.)

Expected duration: E[tau] = exp(m + sigma^2 / 2); median: exp(m).
"""

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

from ..registry import register_model
from .base import BayesianRegression, make_prior


@register_model("bayesian_lognormal")
class BayesianLognormal(BayesianRegression):
    """Normal likelihood on log(duration)."""

    def sigma_name(self):
        # e.g. "sigma_out" or "sigma_der"; set by "sigma_label" in the config
        return f"sigma_{self.options.get('sigma_label', 'tau')}"

    def numpyro_model(self, X, y=None):
        intercept, slopes = self.sample_intercept_and_slopes()
        m = intercept + sum(slopes[j] * X[:, j] for j in range(len(slopes)))
        sigma = numpyro.sample(self.sigma_name(), make_prior(self.priors["sigma"]))
        log_y = None if y is None else jnp.log(y)      # the model is fitted on log(tau)
        numpyro.sample("obs", dist.Normal(m, sigma), obs=log_y)

    def expected_response(self, X):
        """Expected duration E[tau] = exp(m + sigma^2/2) in hours: (S, n)."""
        m = self.linear_predictor_from_draws(X)
        sigma = np.asarray(self.draws[self.sigma_name()])[:, None]
        return np.exp(m + 0.5 * sigma ** 2)

    def median_response(self, X):
        """Median duration exp(m) in hours: (S, n)."""
        return np.exp(self.linear_predictor_from_draws(X))

    def sample_response(self, X, seed):
        """Simulated durations in hours, one per posterior draw: (S, n)."""
        rng = np.random.default_rng(seed)
        m = self.linear_predictor_from_draws(X)
        sigma = np.asarray(self.draws[self.sigma_name()])[:, None]
        return np.exp(m + sigma * rng.standard_normal(m.shape))
