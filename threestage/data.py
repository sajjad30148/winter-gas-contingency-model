"""
Reading the input data and building the dataset of each stage.

Two input tables are expected (see data/README.md for the full schema).

Hourly table: one row per winter hour t
    time   start of the hour
    CEI    cold exposure index (standardized, or raw if "standardize" is on)
    D      electricity demand   (standardized, or raw if "standardize" is on)
    E      1 if one or more events start in the hour, else 0
           (optional: derived from the event table when absent)

Event table: one row per contingency event i
    start_time  start of the event (used to look up CEI and D of its hour)
    s           unit size group: 1 if rated >= 100 MW, else 0
    NAC_norm    normalized net available capacity (0 = full outage)
    tau         duration in hours

Derived event variables (dissertation Eqs. s2_indicator, s3_capacity_loss):
    Z          = 1 if NAC_norm > 0 (partial derating), 0 if full outage
    Delta_cap  = 1 - NAC_norm  (fraction of capacity lost)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd


# Which rows each stage is fitted on (dissertation Chapter 4)
STAGE_SUBSETS = {
    "stage1":         ("hourly", None),      # all winter hours
    "stage2a":        ("events", None),      # all events
    "stage2b":        ("events", "Z == 1"),  # partial deratings only
    "stage3_outage":  ("events", "Z == 0"),  # full outages only
    "stage3_derate":  ("events", "Z == 1"),  # partial deratings only
}


def hhmm_to_hours(value):
    """Convert a duration written as 'hh:mm' to hours (e.g. '12:30' -> 12.5)."""
    if pd.isna(value):
        return np.nan
    hours, minutes = str(value).split(":")[:2]
    return int(hours) + int(minutes) / 60.0


def load_inputs(data_cfg, base_dir):
    """Read, rename and prepare the hourly and event tables.

    Returns (hourly, events, info) where info records what was done
    (rows, standardization constants) so it can be saved with the results.
    """
    base_dir = Path(base_dir)
    hourly = pd.read_csv(base_dir / data_cfg["hourly_file"])
    events = pd.read_csv(base_dir / data_cfg["event_file"])

    # 1. Rename the user's column names to the names used in the dissertation
    hourly = hourly.rename(columns=data_cfg.get("hourly_column_map", {}))
    events = events.rename(columns=data_cfg.get("event_column_map", {}))
    _require(hourly, ["time", "CEI", "D"], "hourly")
    _require(events, ["start_time", "s", "NAC_norm", "tau"], "event")

    # 2. Times rounded down to the hour, so events can be matched to hours
    hourly["time"] = pd.to_datetime(hourly["time"]).dt.floor("h")
    events["start_time"] = pd.to_datetime(events["start_time"])
    events["start_hour"] = events["start_time"].dt.floor("h")

    # 3. Durations may be given in hours or as 'hh:mm' text
    if data_cfg.get("duration_format", "hours") == "hh:mm":
        events["tau"] = events["tau"].apply(hhmm_to_hours)
    events["tau"] = events["tau"].astype(float)

    # 4. Optional standardization of CEI and D with the hourly mean and sd
    info = {"n_hours": len(hourly), "n_events": len(events), "standardization": {}}
    for col in data_cfg.get("standardize", []):
        mean, sd = hourly[col].mean(), hourly[col].std()
        hourly[col] = (hourly[col] - mean) / sd
        info["standardization"][col] = {"mean": float(mean), "sd": float(sd)}

    # 5. Hourly event indicator E_t (derived from the events if not given)
    starts = set(events["start_hour"])
    if "E" not in hourly.columns:
        hourly["E"] = hourly["time"].isin(starts).astype(int)
        info["E_source"] = "derived from event start hours"
    else:
        info["E_source"] = "given in the hourly table"

    # 6. Each event gets CEI and D of its initiation hour. By default they are
    #    looked up in the hourly table, so both tables share one scale. Set
    #    "event_covariates_from_hourly": false to keep CEI and D from the event table.
    if data_cfg.get("event_covariates_from_hourly", True):
        events = events.drop(columns=[c for c in ("CEI", "D") if c in events.columns])
        events = events.merge(hourly[["time", "CEI", "D"]], left_on="start_hour",
                              right_on="time", how="left").drop(columns="time")
        missing = events["CEI"].isna().sum()
        if missing:
            raise ValueError(f"{missing} events start in an hour that is not in the hourly table.")
    else:
        _require(events, ["CEI", "D"], "event")

    # 7. Derived event variables Z and Delta_cap
    events["Z"] = (events["NAC_norm"] > 0).astype(int)
    events["Delta_cap"] = 1.0 - events["NAC_norm"]

    info.update(n_event_hours=int(hourly["E"].sum()),
                n_outages=int((events["Z"] == 0).sum()),
                n_deratings=int((events["Z"] == 1).sum()))
    return hourly, events, info


def stage_data(stage, hourly, events, covariates, response):
    """Return (X, y, table) for one stage: covariates, response and the rows used."""
    source, query = STAGE_SUBSETS[stage]
    table = hourly if source == "hourly" else events
    if query:
        table = table.query(query)
    table = table.dropna(subset=covariates + [response])
    X = table[covariates].to_numpy(dtype=float)
    y = table[response].to_numpy(dtype=float)
    return X, y, table


def save_info(info, path):
    with open(path, "w") as f:
        json.dump(info, f, indent=2)


def _require(df, columns, label):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"The {label} table is missing columns {missing}. "
            f"Columns found: {list(df.columns)}. Use '{label}_column_map' in the "
            "config to map the column names to these names."
        )
