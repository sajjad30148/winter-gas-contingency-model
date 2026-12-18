"""
Front end: fit the three-stage model described in a JSON config file.

Usage
-----
    python run_model.py                                  # uses config/config.json
    python run_model.py --config config/my_config.json
    python run_model.py --stages stage1 stage2a          # fit only some stages

Everything the user would normally change (data files, column names, which model
each stage uses, covariates, priors, sampler settings) is in the config file.

To change the model type of a stage:
    1. Write the new model as a class in a .py file and register it with
       @register_model("new_name"); see examples/custom_beta_regression.py.
    2. In the config, add that file to "plugins" and set "model": "new_name"
       (with its priors) for the stage. No code in threestage/ is changed.
Built-in models: "bayesian_logistic", "bayesian_linear_normal", "bayesian_lognormal".
"""

import argparse

from threestage.pipeline import STAGE_ORDER, run


def main():
    parser = argparse.ArgumentParser(description="Fit the three-stage winter contingency model.")
    parser.add_argument("--config", default="config/config.json", help="path to the JSON config")
    parser.add_argument("--stages", nargs="+", choices=STAGE_ORDER,
                        help="fit only these stages (default: all enabled stages)")
    args = parser.parse_args()
    run(args.config, only_stages=args.stages)


if __name__ == "__main__":
    main()
