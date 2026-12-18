# Input data

The dissertation uses generator event records from the NERC Generating
Availability Data System (GADS). These data are confidential and are **not**
included in this repository. Do not commit them (`.gitignore` excludes
everything in `data/` except this file and `data/example/`).

`data/example/` contains **synthetic** files made by
`examples/make_synthetic_data.py`. They have the right columns and a similar
shape, but the values are invented and do not reproduce any real records or
the dissertation results.

## Hourly table (one row per winter hour *t*)

| Column | Symbol | Description |
|---|---|---|
| `time` | *t* | Start of the hour, e.g. `2014-01-07 18:00:00` |
| `CEI` | CEI<sub>t</sub> | Cold exposure index (Chapter 3), standardized |
| `D` | D<sub>t</sub> | Electricity demand, standardized |
| `E` | E<sub>t</sub> | 1 if one or more events start in the hour, else 0. Optional: derived from the event table if missing. |

## Event table (one row per contingency event *i*)

| Column | Symbol | Description |
|---|---|---|
| `start_time` | | Start of the event. CEI and D of this hour are attached to the event. |
| `s` | s<sub>i</sub> | Unit size group: 1 if the unit is rated at 100 MW or above, else 0 |
| `NAC_norm` | NAC<sub>norm,i</sub> | Normalized net available capacity: 0 for a full outage, between 0 and 1 for a partial derating |
| `tau` | τ<sub>i</sub> | Duration in hours (or `hh:mm` text; set `"duration_format": "hh:mm"`) |

Computed by the code:

| Column | Symbol | Definition |
|---|---|---|
| `Z` | Z<sub>i</sub> | 1 if `NAC_norm` > 0 (partial derating), 0 if full outage |
| `Delta_cap` | Δ<sub>cap,i</sub> | 1 − `NAC_norm`, the fraction of capacity lost |

## Using your own column names

You do not need to rename your files. Map your names to the names above in
`config/config.json`, for example

```json
"event_column_map": {"EventStartTime": "start_time", "D_norm": "D", "duration (hh:mm)": "tau"},
"duration_format": "hh:mm"
```

If CEI and D are not yet standardized, list them under `"standardize"`; the
means and standard deviations used are saved in `data_summary.json` of each run.
