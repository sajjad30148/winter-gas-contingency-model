# Three-stage Bayesian model of winter contingencies in gas-fired generators

Code for the probabilistic framework in Chapter 4 of

> S. U. Mahmud, *A Probabilistic Framework for Modeling Gas-Fired Generator
> Availability During Extreme Winter Weather*, Ph.D. dissertation,
> Washington State University, 2026.

The framework describes a winter-related generator contingency in three
stages. Each stage is a separate Bayesian regression with its own
parameters, so each can be replaced independently.

| Stage | Question | Response | Covariates | Default model |
|---|---|---|---|---|
| 1 | Does an event start in hour *t*? | E<sub>t</sub> ∈ {0, 1} | CEI, D | Logistic regression |
| 2a | Is the event a partial derating or a full outage? | Z<sub>i</sub> ∈ {0, 1} | CEI, D, s | Logistic regression |
| 2b | How much capacity remains in a partial derating? | NAC<sub>norm,i</sub> ∈ (0, 1) | CEI, D, s | Normal linear regression |
| 3 | How long does the event last? | τ<sub>i</sub> (hours) | outage: s; derating: Δ<sub>cap</sub>, s | Lognormal regression |

CEI: standardized cold exposure index; D: standardized electricity demand;
s: unit size group (1 if ≥ 100 MW); Δ<sub>cap</sub> = 1 − NAC<sub>norm</sub>.

This repository contains **the model only**: fitting the three stages and
summarizing their posteriors. Scenario generation, the power-grid
application and the validation analyses of the dissertation are not included.

## Quick start

```bash
pip install -r requirements.txt
python run_model.py --config config/config_quick.json   # about a minute, synthetic data
python run_model.py                                     # full settings of the dissertation
```

The repository ships with **synthetic** example data, so it runs as is. The
GADS data used in the dissertation are confidential and are not included;
see [data/README.md](data/README.md) for the input format.

## Running the model

Run the commands from the repository folder (the folder that contains `run_model.py`).

| Command | What it runs |
|---|---|
| `python run_model.py` | All enabled stages, settings in `config/config.json` |
| `python run_model.py --config config/config_quick.json` | All enabled stages with short chains (quick check) |
| `python run_model.py --config config/my_config.json` | All enabled stages, settings in another config file |
| `python run_model.py --stages stage2b` | Only Stage 2b |
| `python run_model.py --stages stage1 stage2a` | Only Stages 1 and 2a |
| `python run_model.py --help` | Lists the options |

Options:

* `--config`: path to the JSON config. Default: `config/config.json`.
* `--stages`: fit only the listed stages, for this run only. Valid names:
  `stage1`, `stage2a`, `stage2b`, `stage3_outage`, `stage3_derate`.
  Without `--stages`, every stage with `"enabled": true` in the config is fitted.

Two ways to choose stages:

* **In the config** (applies to every run): set `"enabled": false` for a stage to skip it.
* **On the command line** (one run only): `--stages ...`.

When both are used, a stage runs only if it is enabled in the config and listed in `--stages`.

### Running from VS Code

1. Open the repository folder itself (File → Open Folder), not a parent folder,
   because the config path is relative to the folder the program starts in.
2. Select a Python interpreter with the packages installed
   (Command Palette → "Python: Select Interpreter"; then `pip install -r requirements.txt`).
3. Either type a command from the table above in the VS Code terminal, or open
   `run_model.py` and press ▶ (runs `python run_model.py` with no options).

To run with options from the Run and Debug panel (F5), add `.vscode/launch.json`:

```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "Quick check",
      "type": "debugpy",
      "request": "launch",
      "program": "${workspaceFolder}/run_model.py",
      "args": ["--config", "config/config_quick.json"],
      "cwd": "${workspaceFolder}"
    }
  ]
}
```

Add `"--stages", "stage2b"` to `"args"` to fit only some stages.

## How it is organized

```
run_model.py              front end: reads a JSON config and runs the pipeline
config/
  config.json             all settings (data, models, priors, sampler) - the dissertation's
  config_quick.json       same, with short chains for a fast check
threestage/               back end (no need to edit)
  pipeline.py             fits each stage and writes the results folder
  data.py                 reads the inputs, builds each stage's dataset
  registry.py             the plug-in mechanism (model name -> class)
  plots.py                standard figures for any model
  models/
    base.py               StageModel interface and NumPyro fitting helper
    logistic.py           Bayesian logistic regression    (Stages 1, 2a)
    linear.py             Bayesian normal linear regression (Stage 2b)
    lognormal.py          Bayesian lognormal regression   (Stage 3)
examples/
  make_synthetic_data.py  creates the synthetic example data
  custom_beta_regression.py  how to plug in your own model
data/
  README.md               required columns and symbols
  example/                synthetic hourly and event tables
```

## The config file

Everything you would normally change is in `config/config.json`:

* **data**: input files, a map from your column names to the names used here,
  duration format, and optional standardization.
* **mcmc**: NUTS settings. The defaults are those of the dissertation:
  2 chains, 1,000 warm-up and 2,000 retained draws each, target acceptance 0.95.
* **stages**: for each stage, whether it runs, which model it uses, the
  response, the covariates, the parameter symbol and the priors.

Priors are written as `["normal", mean, sd]`, `["half_normal", scale]`,
`["gamma", shape, rate]` or `["exponential", rate]`. The defaults are those of
the dissertation's prior table.

To use a different covariate set, edit the `covariates` list; the parameter
names follow automatically (e.g. adding `"wind"` to Stage 1 creates `beta_wind`).

## Results

Each run creates a new folder `results/<run_name>_<date-time>/`:

```
config_used.json        exact settings of the run
data_summary.json       rows used, number of events, standardization constants
model_summary.csv       all parameters of all stages
stage1/ ... stage3_derate/
  posterior_summary.csv mean, sd, 5/50/95% quantiles, R-hat, effective sample size
  posterior_draws.csv   every posterior draw
  <stage>_posteriors.png  posterior of each parameter
  <stage>_effect.png      expected response with 90% credible interval
```

Parameter names follow the dissertation: `beta_0`, `beta_CEI`, `beta_D`
(Stage 1); `gamma_*` (2a); `delta_*`, `sigma_NAC` (2b); `theta_out_*`,
`sigma_out`, `theta_der_*`, `sigma_der` (3). The dissertation's
θ<sub>1</sub><sup>der</sup> is named `theta_der_Delta_cap` here.

## Plugging in your own model

Any stage can use a different model without changing the package. For
example, a beta regression for Stage 2b:

1. Write a class that inherits from `BayesianRegression` (for a NumPyro model)
   or `StageModel` (anything else) and register it:

   ```python
   from threestage import BayesianRegression, register_model

   @register_model("bayesian_beta")
   class BayesianBetaRegression(BayesianRegression):
       def numpyro_model(self, X, y=None): ...     # priors + likelihood
       def expected_response(self, X): ...         # conditional mean, (draws x n)
       def sample_response(self, X, seed): ...     # simulated outcomes, (draws x n)
   ```

2. Add the file to `"plugins"` in the config and set `"model": "bayesian_beta"`
   for that stage.

A complete, working version is in
[examples/custom_beta_regression.py](examples/custom_beta_regression.py).

## Modeling assumptions

As in the dissertation: hourly event starts are conditionally independent
given CEI and D (no temporal dependence); units are treated as one statewide
fleet (no spatial dependence); event outcomes are independent of each other;
duration depends on cold exposure and demand only through the event type and
remaining capacity; and the coefficients are the same in all winters.

## Citation

If you use this code, please cite the dissertation above and

> S. U. Mahmud and A. Dubey, "A multi-stage probabilistic framework to
> estimate gas-fired generator performance during extreme winter weather,"
> arXiv:2610.04368, 2026.
