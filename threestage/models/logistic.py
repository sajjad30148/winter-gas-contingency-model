"""
Bayesian logistic regression (Stage 1 and Stage 2a).

Stage 1  (dissertation Eq. s1_logistic_specific):
    E_t | x_t ~ Bernoulli(p_t),   p_t = sigma(beta_0 + beta_CEI CEI_t + beta_D D_t)

Stage 2a (dissertation Eq. s2_logit_specific):
    Z_i | x_i ~ Bernoulli(pi_i),  pi_i = sigma(gamma_0 + gamma_CEI CEI_i
                                                + gamma_D D_i + gamma_s s_i)

sigma(.) is the logistic function 1 / (1 + exp(-eta)).
"""

import numpy as np
import numpyro
import numpyro.distributions as dist

from ..registry import register_model
from .base import BayesianRegression


def logistic(eta):
    """Inverse-logit: maps the linear predictor to a probability."""
    return 1.0 / (1.0 + np.exp(-eta))


@register_model("bayesian_logistic")
class BayesianLogistic(BayesianRegression):
    """Bernoulli likelihood with a logit link."""

    def numpyro_model(self, X, y=None):
        intercept, slopes = self.sample_intercept_and_slopes()
        eta = intercept + sum(slopes[j] * X[:, j] for j in range(len(slopes)))
        numpyro.sample("obs", dist.Bernoulli(logits=eta), obs=y)

    def expected_response(self, X):
        """Probability of the outcome (p_t or pi_i) for each draw: (S, n)."""
        return logistic(self.linear_predictor_from_draws(X))

    def sample_response(self, X, seed):
        """Simulated 0/1 outcomes, one per posterior draw: (S, n)."""
        rng = np.random.default_rng(seed)
        p = self.expected_response(X)
        return (rng.random(p.shape) < p).astype(int)
