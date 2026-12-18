"""
Create SYNTHETIC input files so the pipeline can be run without the
confidential NERC GADS data.

The numbers are invented. They have the same columns, types and rough
shape as the data described in the dissertation (rare event hours, a mix
of full outages and partial deratings, right-skewed durations), but they
do NOT reproduce any real generator records or the dissertation results.

    python examples/make_synthetic_data.py

writes data/example/hourly_synthetic.csv and data/example/events_synthetic.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
OUT = Path(__file__).resolve().parent.parent / "data" / "example"
OUT.mkdir(parents=True, exist_ok=True)


def logistic(eta):
    return 1.0 / (1.0 + np.exp(-eta))


# ---------------------------------------------------------------------------
# Hourly table: 8 winters (December-February), standardized CEI and D
# ---------------------------------------------------------------------------
hours = []
for year in range(2010, 2018):
    hours.append(pd.date_range(f"{year}-12-01", f"{year + 1}-02-28 23:00", freq="h"))
time = pd.DatetimeIndex(np.concatenate(hours))
n = len(time)

# Cold exposure: a slowly varying (autocorrelated) series with occasional cold spells
cei = np.zeros(n)
for t in range(1, n):
    cei[t] = 0.97 * cei[t - 1] + rng.normal(0, 0.25)
cei = (cei - cei.mean()) / cei.std()

# Demand: daily cycle plus a part that follows cold exposure
hour_of_day = time.hour.to_numpy()
daily = np.sin(2 * np.pi * (hour_of_day - 6) / 24)
demand = 0.6 * daily + 0.5 * cei + rng.normal(0, 0.4, n)
demand = (demand - demand.mean()) / demand.std()

# Stage 1 (invented coefficients): P(an event starts in hour t)
p_t = logistic(-5.2 + 0.9 * cei + 0.4 * demand)
E = (rng.random(n) < p_t).astype(int)

hourly = pd.DataFrame({"time": time, "CEI": cei.round(4), "D": demand.round(4), "E": E})

# ---------------------------------------------------------------------------
# Event table: 1 or 2 events in each event hour
# ---------------------------------------------------------------------------
rows = []
for t in np.flatnonzero(E):
    for _ in range(1 + (rng.random() < 0.3)):
        s = int(rng.random() < 0.45)                                   # unit size group
        pi = logistic(-0.3 + 0.2 * cei[t] - 0.1 * demand[t] + 0.8 * s)  # Stage 2a
        if rng.random() < pi:                                          # partial derating
            nac = float(np.clip(rng.normal(0.62 - 0.03 * cei[t] + 0.05 * s, 0.18), 0.02, 0.98))
            log_tau = rng.normal(0.4 + 1.2 * (1 - nac) + 0.2 * s, 1.0)  # Stage 3, derating
        else:                                                          # full outage
            nac = 0.0
            log_tau = rng.normal(1.4 + 0.3 * s, 1.4)                   # Stage 3, outage
        start = time[t] + pd.Timedelta(minutes=int(rng.integers(0, 60)))
        rows.append(dict(start_time=start, s=s, NAC_norm=round(nac, 4),
                         tau=round(float(np.exp(log_tau)), 2)))

events = pd.DataFrame(rows)
events.insert(0, "event_id", np.arange(1, len(events) + 1))

hourly.to_csv(OUT / "hourly_synthetic.csv", index=False)
events.to_csv(OUT / "events_synthetic.csv", index=False)
print(f"{n:,} hours ({E.sum()} with an event start), {len(events)} events "
      f"({(events.NAC_norm == 0).sum()} outages) written to {OUT}")
