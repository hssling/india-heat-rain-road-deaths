"""Population-weighted state-month humid-heat exposures, 2014-2024, from NASA POWER daily point data.

Inputs : NASA POWER daily data (MERRA-2 based, 0.5 x 0.625 deg) for every district representative point, fetched and
         cached as one JSON per POWER grid cell by the companion heat-recording project (github.com/hssling/
         india-heat-death-recording, src/05_fetch_power.py); district -> cell map and Census-2011 weights in
         district_points.csv, built on the same complete 2011 geography as src/geography.py.
Metrics (per state-month, Census-2011-population-weighted mean over districts of the district-month mean):
  tw_mean    mean daily wet-bulb temperature (POWER T2MWET, C)
  rh_mean    mean daily relative humidity at 2 m (%)
  tmax_power mean daily maximum temperature (POWER T2M_MAX, C) -- used only to check agreement with IMD tmax
No climatological normal is needed: every model includes state x calendar-month fixed effects, which absorb any
fixed state x calendar-month baseline, so raw monthly means and anomalies give identical coefficients.
Output : data/state_month_humidity_2014_2024.csv  (derived values; POWER data are open)
"""
import json, pathlib
import numpy as np, pandas as pd

P = pathlib.Path(__file__).resolve().parents[1]
H = P / "data/raw"   # district_points.csv (included) + power/<cell>.json (see README)
pts = pd.read_csv(H / "district_points.csv")
VARS = {"T2MWET": "tw_mean", "RH2M": "rh_mean", "T2M_MAX": "tmax_power"}

series = {}
for cell in pts.cell.unique():
    j = json.loads((H / "power" / f"{cell}.json").read_text())
    df = pd.DataFrame({v: pd.Series(j[v]) for v in VARS}).astype(float)
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df[df <= -999] = np.nan
    series[cell] = df.groupby(df.index.to_period("M")).mean()          # district-month means (cell level)
miss = {c: int(s.isna().sum().sum()) for c, s in series.items() if s.isna().any().any()}
print(f"{len(pts)} districts, {len(series)} POWER cells; cells with any missing month-values: {len(miss)}")

rows = []
for unit, grp in pts.groupby("unit"):
    w = grp.population.to_numpy(float)
    if w.sum() == 0:
        continue
    stack = np.stack([series[c].to_numpy() for c in grp.cell])          # districts x months x vars
    ww = np.where(np.isnan(stack), 0, w[:, None, None])
    val = np.nansum(stack * ww, 0) / ww.sum(0)
    idx = series[grp.cell.iloc[0]].index
    rows.append(pd.DataFrame(val, columns=list(VARS.values())).assign(state=unit, date=idx.to_timestamp()))
out = pd.concat(rows)[["state", "date", *VARS.values()]]
out.to_csv(P / "data/state_month_humidity_2014_2024.csv", index=False)
print("saved", out.shape, "| states:", out.state.nunique(), "| months:", out.date.nunique())
print(out.groupby("state")[["tw_mean", "rh_mean"]].mean().round(1).sort_values("tw_mean").iloc[[0, 1, -2, -1]])
