"""
The back end: reads the config, fits each enabled stage, saves the results.

Results go to   <output_dir>/<run_name>_<YYYYmmdd-HHMMSS>/
    config_used.json         exact config of this run
    data_summary.json        rows used, event counts, standardization constants
    model_summary.csv        all parameters of all stages in one table
    <stage>/
        posterior_summary.csv    mean, sd, 5/50/95% quantiles, R-hat, ESS
        posterior_draws.csv      every posterior draw (for later simulation)
        <stage>_posteriors.png   parameter histograms
        <stage>_effect.png       expected response with 90% interval
"""

import importlib.util
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import models  # noqa: F401  (registers the built-in models)
from .data import load_inputs, save_info, stage_data
from .plots import plot_effect, plot_posteriors
from .registry import get_model_class

STAGE_ORDER = ["stage1", "stage2a", "stage2b", "stage3_outage", "stage3_derate"]


def load_plugins(paths, base_dir):
    """Import user model files so their @register_model classes become available."""
    for p in paths:
        path = (Path(base_dir) / p).resolve()
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        print(f"  plugin loaded: {path.name}")


def make_run_dir(output_dir, run_name):
    """Create results/<run_name>_<timestamp>/ and return its path."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(output_dir) / f"{run_name}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def run(config_path, only_stages=None):
    """Fit the three-stage model as described by the config file."""
    config_path = Path(config_path).resolve()
    base_dir = config_path.parent.parent          # repository root (config/ is one level down)
    cfg = json.loads(config_path.read_text())

    run_dir = make_run_dir(base_dir / cfg.get("output_dir", "results"),
                           cfg.get("run_name", "run"))
    shutil.copy(config_path, run_dir / "config_used.json")
    print(f"Results folder: {run_dir}")

    load_plugins(cfg.get("plugins", []), base_dir)

    hourly, events, info = load_inputs(cfg["data"], base_dir)
    save_info(info, run_dir / "data_summary.json")
    print(f"Data: {info['n_hours']:,} hours ({info['n_event_hours']} with an event start), "
          f"{info['n_events']} events ({info['n_outages']} full outages, "
          f"{info['n_deratings']} partial deratings)")

    all_tables = []
    for k, stage in enumerate(STAGE_ORDER):
        scfg = cfg["stages"].get(stage, {})
        if not scfg.get("enabled", True) or (only_stages and stage not in only_stages):
            continue

        X, y, table = stage_data(stage, hourly, events, scfg["covariates"], scfg["response"])
        ModelClass = get_model_class(scfg["model"])
        model = ModelClass(covariates=scfg["covariates"], priors=scfg.get("priors"),
                           symbol=scfg.get("symbol", "b"), **scfg.get("options", {}))

        print(f"\n[{stage}] {scfg['model']}: {scfg['response']} ~ "
              f"{' + '.join(scfg['covariates'])}  (n = {len(y)})")
        t0 = time.time()
        model.fit(X, y, cfg.get("mcmc", {}), seed=cfg.get("seed", 0) + k)
        print(f"  fitted in {time.time() - t0:.1f} s")

        out = run_dir / stage
        out.mkdir()
        summary = model.parameter_summary()
        summary.insert(0, "stage", stage)
        summary.to_csv(out / "posterior_summary.csv", index=False)
        model.draws_table().to_csv(out / "posterior_draws.csv", index=False)
        plot_posteriors(model, out / f"{stage}_posteriors.png")
        plot_effect(stage, model, table, scfg["response"], out / f"{stage}_effect.png")
        print(summary.drop(columns="stage").round(3).to_string(index=False))
        all_tables.append(summary)

    if all_tables:
        pd.concat(all_tables).to_csv(run_dir / "model_summary.csv", index=False)
    print(f"\nDone. Results saved in {run_dir}")
    return run_dir
