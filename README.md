# Temperature, rainfall and road traffic deaths in India

This repository holds data and code for an analysis of monthly road traffic deaths in 22 Indian states, 2014–2024 (2,750 state-months; 1.61 million deaths). Deaths are linked to population-weighted temperature and rainfall anomalies from India Meteorological Department gridded data, measured relative to the 1991–2020 normal. Effects are identified within states, after removing each state's seasonal pattern and national month-to-month shocks.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24061153.svg)](https://doi.org/10.5281/zenodo.24061153)
[![reproduce-and-verify](https://github.com/hssling/india-heat-rain-road-deaths/actions/workflows/verify.yml/badge.svg)](https://github.com/hssling/india-heat-rain-road-deaths/actions/workflows/verify.yml)

**Status.** The accompanying manuscript is being submitted for publication. Please cite this archive until the article is out: Siddalingaiah H S. *Temperature and rainfall anomalies and road traffic deaths in 22 Indian states, 2014–2024: data and code* (v1.2.0). Zenodo; 2026. https://doi.org/10.5281/zenodo.24691318 (this version; the concept DOI https://doi.org/10.5281/zenodo.24061153 always resolves to the latest version).

**v1.2.0 (2026-11-30).**
- Weather exposures were rebuilt on a complete 2011 district geography (`src/geography.py`). v1.1.0 left about 7% of India uncovered and weighted 18 state outline polygons as districts. Estimates shift by at most 0.58 percentage points.
- Hot-month offset accounting is now like-for-like. v1.1.0's "about 89% displaced" compared the hot-month excess with a net summed over all months, which is not a valid comparison.
- New robustness and mechanism analyses (`src/strengthen.py`):
  - wild cluster bootstrap;
  - leave-one-state-out;
  - distributed lags 0–3;
  - displacement in crashes and injuries;
  - state-specific trends;
  - humid heat from NASA POWER (`src/build_humidity.py`).
- The lag-2 term is now taken from the full weather series.

## Main findings: hot months bring road deaths forward

| Bayesian hierarchical model, national effect | Same month | Next month | Net (0–1 month) |
|---|---|---|---|
| Temperature anomaly +1 °C | +1.27% (0.43 to 2.09) | −0.89% (−1.72 to −0.06) | **+0.35% (−0.63 to 1.33)** |
| Rainfall anomaly +100 mm | −1.27% (−2.48 to 0.03) | −1.05% (−2.31 to 0.19) | **−2.34% (−3.97 to −0.56)** |

- **Most heat deaths were brought forward, not added.** Over 2014–2024, hotter-than-normal months produced about 9,890 same-month excess deaths (95% CrI 3,410 to 16,220). The following months had a deficit of about 7,130 (690 to 13,310), so about 72% (9% to 184%) of the excess was offset.
- **The offset is complete within a month and robust.**
  - Cumulative effects over 0–2 and 0–3 months are +0.15% and +0.28%.
  - Wild cluster bootstrap p is 0.007 (same month) and 0.008 (next month).
  - The next-month deficit holds when any single state is dropped (p ≤ 0.021) and when state trends are added.
- **What moves in time is crashes.** The next-month deficit also appears in accidents (−0.66%), and case fatality is unchanged.
- **Hot, dry months, not humid heat.** Wet-bulb temperature is not associated with more deaths. The temperature anomaly correlates −0.64 with relative humidity, and the effect is concentrated in the monsoon (breaks). Absolute heat thresholds show no effect, and the effect is weaker in hot-climate states.
- **The falsification test passes.** Next month's weather does not predict current deaths.
- **Naive projections overstate the risk.** For a sustained +2 °C warming, a same-month model gives +2.56% annual deaths, against +0.71% (−1.26 to +2.67) with displacement modelled.
- **Rain.** Same-month rain lowers deaths (wild bootstrap p = 0.044). The fixed-effects net over 0–1 months is less certain under the wild bootstrap (p = 0.093).
- **The results do not depend on the priors.** With priors 4 to 20 times wider, net heat is +0.35% to +0.36% and net rain −2.32% to −2.33% (`outputs/bayes_prior_sensitivity.csv`).

## Reproduce

```bash
pip install -r requirements.txt
python verify.py          # recomputes 160 reported numbers from data/ and outputs/ (seconds)
python run_pipeline.py    # re-runs the fixed-effects and Poisson analyses, the figure, then verify
```

Optional steps:

- **Robustness and mechanism analyses** (wild bootstrap, leave-one-state-out, lags, outcomes, trends, humid heat; Table 2, Tables S7–S8; about 5 minutes): `python run_pipeline.py --strengthen`.
- **Refit the Bayesian model** (NumPyro, about 8 minutes): `pip install -r requirements-bayes.txt`, then `python run_pipeline.py --bayes`.
- **Re-run the prior sensitivity analysis** (supplementary Table S5; same requirements): `python run_pipeline.py --prior-sensitivity`.
- **Rebuild the weather exposures** (`pip install -r requirements-build.txt`): run `python run_pipeline.py --build`. This downloads about 0.9 GB of IMD gridded data with [imdlib](https://doi.org/10.1016/j.envsoft.2023.105869).
  - It also needs a Census 2011 district boundary file at `data/raw/districts_v2.geojson`, which is not redistributed here because its licence is not clearly open. Any versioned district file with Census 2011 district codes (`dt_code`), district and state names (`district`, `st_nm`) and a `year` field works; see [DataMeet](https://github.com/datameet/maps). `src/geography.py` fills post-2011 territory back into 2011 districts.
  - The humid-heat exposures (`data/state_month_humidity_2014_2024.csv`) come from NASA POWER daily point data. To rebuild them, fetch one JSON per POWER cell listed in `data/raw/district_points.csv` into `data/raw/power/` (see the companion repository [india-heat-death-recording](https://github.com/hssling/india-heat-death-recording), `src/05_fetch_power.py`), then run `src/build_humidity.py`.

GitHub Actions re-runs the fixed-effects and Poisson analyses on Linux and runs `verify.py` on every push.

## Contents

| Path | Contents |
|---|---|
| `data/rai_state_month_2014_2024.csv` | State × month road deaths, accidents and injuries, 2014–2024. Taken from the annexures of MoRTH's *Road Accidents in India* and reconciled to national totals. Archived with the MV Act fines study ([doi:10.5281/zenodo.24055110](https://doi.org/10.5281/zenodo.24055110)). |
| `data/state_month_weather_1991_2024.csv` | State × month weather for 35 units, 1991–2024: mean maximum and minimum temperature, days at or above 35 °C and 40 °C, total rainfall, rain days, heavy-rain days, and anomalies against the 1991–2020 normal. Population-weighted using Census 2011 districts. |
| `data/raw/census2011.csv` | Census 2011 district populations, used for the population weights. |
| `data/state_month_humidity_2014_2024.csv` | State × month wet-bulb temperature, relative humidity and maximum temperature from NASA POWER, 2014–2024, population-weighted. |
| `data/raw/district_points.csv` | District representative points, POWER grid cells and Census 2011 weights used for the humidity exposures. |
| `src/geography.py` | Complete 2011 district geography: post-2011 territory returned to 2011 parents, state outlines dropped, Telangana weights. |
| `src/build_exposures.py` | Builds the state-month weather exposures from IMD gridded data (Pai et al. 2014; Srivastava et al. 2009). |
| `src/build_humidity.py` | Builds the state-month humid-heat exposures from NASA POWER daily point data. |
| `src/strengthen.py` | Wild cluster bootstrap, leave-one-state-out, distributed lags 0–3, displacement in crashes and injuries, state trends, humid heat, offset share (Table 2, Tables S7–S8). |
| `src/analysis_fe.py` | Fixed-effects analyses: joint heat and rain, lags and leads, cumulative effects, relative versus absolute heat, outcomes, seasons, bins. |
| `src/robust_ppml.py` | Poisson pseudo-maximum-likelihood robustness checks. |
| `src/bayes_hier.py` | Bayesian hierarchical negative-binomial model with state-varying lagged effects, displacement accounting and the projection contrast. |
| `src/bayes_prior_sensitivity.py` | Refits the Bayesian model under the main, wide and vague priors and reports national effects, state ranges and convergence diagnostics (supplementary Table S5). |
| `src/kill_check.py`, `src/fig_heat.py` | Initial screening analysis; Figures 1 and 2 (one graph per file, as submitted) and a combined two-panel version. |
| `outputs/` | Results tables, posterior draws and log, figure. |
| `results/expected_key_results.json` | Values reported in the manuscript, checked by `verify.py`. |

## Licences

- **Code:** MIT.
- **Derived data:** CC BY 4.0.
- **IMD gridded data and MoRTH reports:** Government of India sources, cited and not redistributed here. The MoRTH reports are in the fines-study archive.

## Author

Siddalingaiah H S, Department of Community Medicine, Shridevi Institute of Medical Sciences and Research Hospital, Tumakuru, Karnataka, India. ORCID [0000-0002-4771-8285](https://orcid.org/0000-0002-4771-8285).
