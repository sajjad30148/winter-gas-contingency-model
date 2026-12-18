"""Stage models. Importing this package registers the built-in models."""
from .base import StageModel, BayesianRegression, make_prior  # noqa: F401
from .logistic import BayesianLogistic  # noqa: F401
from .linear import BayesianLinearNormal  # noqa: F401
from .lognormal import BayesianLognormal  # noqa: F401
