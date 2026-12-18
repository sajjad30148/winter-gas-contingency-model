"""
threestage: the three-stage Bayesian model of winter contingencies in
gas-fired generators (S. U. Mahmud, PhD dissertation, Washington State
University, 2026, Chapter 4).

    Stage 1   P(an event starts in hour t)                 logistic
    Stage 2a  P(partial derating rather than full outage)  logistic
    Stage 2b  remaining capacity NAC_norm of a derating    normal linear
    Stage 3   event duration tau (outages, deratings)      lognormal

Run it with  `python run_model.py --config config/config.json`.
"""

from .registry import register_model, get_model_class, MODEL_REGISTRY  # noqa: F401
from .models import StageModel, BayesianRegression, make_prior  # noqa: F401
