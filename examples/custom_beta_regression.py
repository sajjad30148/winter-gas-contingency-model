"""
Example of plugging in a user-written model: a Bayesian BETA regression for
Stage 2b, as an alternative to the normal linear regression.

Why: NAC_norm of a partial derating lies between 0 and 1. A beta
distribution respects that range by construction, so no clipping is needed.

Model
    NAC_norm_i | Z_i = 1, x_i ~ Beta(mu_i * phi, (1 - mu_i) * phi)
    logit(mu_i) = delta_0 + delta_CEI CEI_i + delta_D D_i + delta_s s_i
    mu_i  : mean remaining capacity,  phi : precision (larger = less spread)

How to use it
    1. In config/config.json add this file to the plugin list:
           "plugins": ["examples/custom_beta_regression.py"]
    2. Change Stage 2b to use it (the intercept prior is now on the logit scale):
           "stage2b": {
               "model": "bayesian_beta",
               "symbol": "delta",
               "response": "NAC_norm",
               "covariates": ["CEI", "D", "s"],
               "priors": {"intercept": ["normal", 0, 1.5],
                          "slopes": ["normal", 0, 1],
                          "phi": ["gamma", 2, 0.1]}
           }
    3. Run  python run_model.py  as usual. The results folder, tables and
       figures are produced exactly as for the built-in models.

The same three steps work for any stage: inherit from BayesianRegression
(or StageModel if the model does not use NumPyro), register the class under a
new name, and implement numpyro_model, expected_response and sample_response.
"""

import numpy as np
import numpyro
import numpyro.distributions as dist
from jax.nn import sigmoid

from threestage import BayesianRegression, make_prior, register_model


@register_model("bayesian_beta")
class BayesianBetaRegression(BayesianRegression):

    def numpyro_model(self, X, y=None):
        # Intercept and slopes come from the shared helper (names delta_0, delta_CEI, ...)
        intercept, slopes = self.sample_intercept_and_slopes()
        eta = intercept + sum(slopes[j] * X[:, j] for j in range(len(slopes)))
        mu = sigmoid(eta)                                     # mean in (0, 1)
        phi = numpyro.sample("phi", make_prior(self.priors["phi"]))
        numpyro.sample("obs", dist.Beta(mu * phi, (1.0 - mu) * phi), obs=y)

    def expected_response(self, X):
        """Mean remaining capacity mu(x) for each posterior draw: (S, n)."""
        return 1.0 / (1.0 + np.exp(-self.linear_predictor_from_draws(X)))

    def sample_response(self, X, seed):
        """Simulated NAC_norm values for each posterior draw: (S, n)."""
        rng = np.random.default_rng(seed)
        mu = self.expected_response(X)
        phi = np.asarray(self.draws["phi"])[:, None]
        return rng.beta(mu * phi, (1.0 - mu) * phi)
