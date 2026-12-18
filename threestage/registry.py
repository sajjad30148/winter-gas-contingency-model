"""
Model registry: the "plug-in" mechanism.

Every stage model is a Python class registered under a short name. The
config file chooses a model for each stage by that name, for example

    "stage2b": {"model": "bayesian_linear_normal", ...}

To try a different model for a stage (for example a beta regression for
Stage 2b), write a class that inherits from `StageModel`, decorate it with
`@register_model("my_name")`, list its file under "plugins" in the config,
and set "model": "my_name" for that stage. Nothing else has to change.
See examples/custom_beta_regression.py.
"""

MODEL_REGISTRY = {}


def register_model(name):
    """Class decorator that makes a model available to the config by `name`."""

    def decorator(cls):
        if name in MODEL_REGISTRY:
            raise ValueError(f"A model named '{name}' is already registered.")
        cls.registry_name = name
        MODEL_REGISTRY[name] = cls
        return cls

    return decorator


def get_model_class(name):
    """Return the class registered under `name`, with a helpful error if missing."""
    if name not in MODEL_REGISTRY:
        known = ", ".join(sorted(MODEL_REGISTRY)) or "(none)"
        raise KeyError(
            f"No model named '{name}'. Registered models: {known}. "
            "If it is a user-written model, list its file under 'plugins' in the config."
        )
    return MODEL_REGISTRY[name]
