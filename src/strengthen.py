"""Robustness and mechanism analyses added after the first submission (2026-11-30).

Same panel, units, exclusions and fixed effects as analysis_fe.py (state x calendar-month + national month FE; COVID
months dropped; 22 states averaging >= 50 deaths/month). Outputs: outputs/strengthen_results.csv,
outputs/strengthen_loo.csv, outputs/strengthen_offset.csv.

  W  Wild cluster bootstrap (restricted, WCR; Webb six-point weights; 9,999 replications; Cameron, Gelbach & Miller
     2008; Webb 2023) p-values for the key terms, because 22 clusters is few for asymptotic cluster-robust inference.
  L  Leave-one-state-out: same-month heat, next-month heat, net heat and net rain from the lag model, dropping each
     state in turn (outputs/strengthen_loo.csv).
  K  Distributed lags 0-3: cumulative heat effect over 0-1, 0-2 and 0-3 months, each on the common sample with all
     lags observed (no zero-filling), to show whether the offset is complete after one month.
  M  Mechanism: the lag model for accidents and injuries (is the next-month deficit in crashes, not only deaths?).
  T  State-specific linear time trends added to the fixed effects (lag model).
  H  Humid heat: monthly mean wet-bulb temperature and relative humidity (NASA POWER, build_humidity.py), alone,
     jointly with the IMD temperature anomaly, and in the lag model.
  O  Offset share from the Bayesian posterior (bayes_hier_draws.npz): -B1/B0, P(B1 < 0), P(offset > 50%).
"""
import pathlib
import numpy as np, pandas as pd

P = pathlib.Path(__file__).resolve().parents[1]
rng = np.random.default_rng(20261130)
deaths = pd.read_csv(P / "data/rai_state_month_2014_2024.csv", parse_dates=["date"])
wx = pd.read_csv(P / "data/state_month_weather_1991_2024.csv", parse_dates=["date"]).sort_values(["state", "date"])
hum = pd.read_csv(P / "data/state_month_humidity_2014_2024.csv", parse_dates=["date"]).sort_values(["state", "date"])
wx["T"] = wx.tmax_mean_anom; wx["R"] = wx.rain_total_anom / 100
for k in (1, 2, 3):
    wx[f"T_l{k}"] = wx.groupby("state")["T"].shift(k)
    wx[f"R_l{k}"] = wx.groupby("state")["R"].shift(k)
hum["TW"] = hum.tw_mean; hum["RH"] = hum.rh_mean / 10                                # RH per 10 percentage points
hum["TW_l1"] = hum.groupby("state")["TW"].shift(1)
d = deaths.merge(wx, on=["state", "date"], how="left").merge(hum[["state", "date", "TW", "RH", "TW_l1", "tmax_power"]],
                                                            on=["state", "date"], how="left")
COVID = {f"{y}-{m:02d}" for y, ms in ((2020, range(3, 7)), (2021, range(4, 7))) for m in ms}
d = d[~d.date.dt.strftime("%Y-%m").isin(COVID)]
size = d.groupby("state").killed.mean()
d = d[d.state.isin(size[size >= 50].index)].copy()
d = d[(d.killed > 0) & (d.acc > 0) & (d.inj > 0)]
d["sc"] = d.state + "_" + d.date.dt.month.astype(str); d["ym"] = d.date.dt.strftime("%Y-%m")
for v, src in (("ly", "killed"), ("la", "acc"), ("li", "inj")): d[v] = np.log(d[src])
d["trend"] = (d.date.dt.year - 2019) + (d.date.dt.month - 6.5) / 12
print(f"{d.state.nunique()} states, {len(d)} state-months")
print("IMD vs POWER monthly tmax, within state x calendar month (r):",
      round(d.groupby("sc")[["tmax_mean", "tmax_power"]].transform(lambda s: s - s.mean()).corr().iloc[0, 1], 3))
Z = 1.959963984540054
rows = []


def design(data, xcols, ycol, trends=False):
    data = data.dropna(subset=[ycol] + xcols)
    D = pd.get_dummies(data[["sc", "ym"]].astype(str)).astype(float)
    if trends:                                                                         # state-specific linear trends
        D = pd.concat([D, pd.get_dummies(data.state).astype(float).mul(data.trend.values, axis=0).add_prefix("tr_")], axis=1)
    Dc = np.column_stack([np.ones(len(data)), D.values])
    U, s, _ = np.linalg.svd(Dc, full_matrices=False)
    Q = U[:, s > s.max() * max(Dc.shape) * np.finfo(float).eps]
    res = lambda v: v - Q @ (Q.T @ v)
    y = res(data[ycol].to_numpy(float)); X = np.column_stack([res(data[c].to_numpy(float)) for c in xcols])
    g = pd.factorize(data.state)[0]
    K = Q.shape[1] + len(xcols)
    return y, X, g, K, data


def crve(X, e, g, K):
    """CR1 cluster-robust covariance with the same small-sample factor as analysis_fe.fwl."""
    XtXi = np.linalg.inv(X.T @ X); G = int(g.max()) + 1; N = len(e)
    S = np.zeros((G, X.shape[1])); np.add.at(S, g, X * e[:, None])
    return XtXi @ (S.T @ S) @ XtXi * (G / (G - 1)) * ((N - 1) / (N - K))


def ols(y, X, g, K):
    b = np.linalg.solve(X.T @ X, X.T @ y); return b, crve(X, y - X @ b, g, K)


WEBB = np.array([-np.sqrt(1.5), -1, -np.sqrt(0.5), np.sqrt(0.5), 1, np.sqrt(1.5)])


def wild_p(y, X, g, K, w, B=9999):
    """Restricted wild cluster bootstrap-t p-value for H0: w'b = 0 (Webb weights)."""
    XtXi = np.linalg.inv(X.T @ X)
    b, V = ols(y, X, g, K); t0 = (w @ b) / np.sqrt(w @ V @ w)
    br = b - XtXi @ w * (w @ b) / (w @ XtXi @ w)                                          # restricted estimate
    er = y - X @ br; fit = X @ br; G = int(g.max()) + 1
    v = rng.choice(WEBB, size=(B, G))
    ts = np.empty(B)
    for i in range(B):
        ys = fit + er * v[i, g]
        bs, Vs = ols(ys, X, g, K)
        ts[i] = (w @ bs) / np.sqrt(w @ Vs @ w)
    return float((np.abs(ts) >= abs(t0)).mean())


def add(block, label, term, y, X, g, K, w, wild=False):
    b, V = ols(y, X, g, K); est = float(w @ b); se = float(np.sqrt(w @ V @ w))
    from math import erf, sqrt
    r = dict(block=block, analysis=label, term=term, pct=100 * np.expm1(est), lo=100 * np.expm1(est - Z * se),
             hi=100 * np.expm1(est + Z * se), p=2 * (1 - 0.5 * (1 + erf(abs(est / se) / sqrt(2)))), n=len(y))
    if wild:
        r["p_wild"] = wild_p(y, X, g, K, w)
    rows.append(r)


def unit(k, i):
    w = np.zeros(k); w[i] = 1; return w


# ---- W: wild cluster bootstrap for the key terms ----
y, X, g, K, _ = design(d, ["T", "R"], "ly")
for i, t in enumerate(["T", "R"]):
    add("W", "joint (same month)", t, y, X, g, K, unit(2, i), wild=True)
lagcols = ["T", "T_l1", "R", "R_l1"]
y, X, g, K, _ = design(d, lagcols, "ly")
for i, t in enumerate(lagcols):
    add("W", "lag model", t, y, X, g, K, unit(4, i), wild=True)
add("W", "lag model", "heat net 0-1", y, X, g, K, np.array([1, 1, 0, 0.]), wild=True)
add("W", "lag model", "rain net 0-1", y, X, g, K, np.array([0, 0, 1, 1.]), wild=True)
d["T_lead"] = d.groupby("state")["T"].shift(-1); d["R_lead"] = d.groupby("state")["R"].shift(-1)
# leads computed on the analysis panel would skip excluded months; take them from the full weather series instead
lead = wx.assign(T_lead=wx.groupby("state")["T"].shift(-1), R_lead=wx.groupby("state")["R"].shift(-1))[["state", "date", "T_lead", "R_lead"]]
d = d.drop(columns=["T_lead", "R_lead"]).merge(lead, on=["state", "date"], how="left")
y, X, g, K, _ = design(d, ["T", "R", "T_lead", "R_lead"], "ly")
for i, t in enumerate(["T_lead", "R_lead"]):
    add("W", "falsification (leads)", t, y, X, g, K, unit(4, i + 2), wild=True)
print("W done", flush=True)

# ---- K: distributed lags 0-3 on a common sample ----
common = d.dropna(subset=["T_l1", "T_l2", "T_l3", "R_l1", "R_l2", "R_l3"])
for L in (1, 2, 3):
    cols = ["T"] + [f"T_l{k}" for k in range(1, L + 1)] + ["R"] + [f"R_l{k}" for k in range(1, L + 1)]
    y, X, g, K, _ = design(common, cols, "ly")
    k = len(cols)
    add("K", f"lags 0-{L} (common sample)", f"heat same month", y, X, g, K, unit(k, 0))
    add("K", f"lags 0-{L} (common sample)", f"heat cumulative 0-{L}", y, X, g, K, np.r_[np.ones(L + 1), np.zeros(L + 1)])
    add("K", f"lags 0-{L} (common sample)", f"rain cumulative 0-{L}", y, X, g, K, np.r_[np.zeros(L + 1), np.ones(L + 1)])

# ---- M: displacement in crashes and injuries ----
for v, lab in (("ly", "deaths"), ("la", "accidents"), ("li", "injuries")):
    y, X, g, K, _ = design(d, lagcols, v)
    add("M", f"lag model: {lab}", "heat same month", y, X, g, K, unit(4, 0))
    add("M", f"lag model: {lab}", "heat next month", y, X, g, K, unit(4, 1))
    add("M", f"lag model: {lab}", "heat net 0-1", y, X, g, K, np.array([1, 1, 0, 0.]))
    add("M", f"lag model: {lab}", "rain net 0-1", y, X, g, K, np.array([0, 0, 1, 1.]))

# ---- T: state-specific linear trends ----
y, X, g, K, _ = design(d, lagcols, "ly", trends=True)
for lab, w in (("heat same month", unit(4, 0)), ("heat next month", unit(4, 1)), ("heat net 0-1", np.array([1, 1, 0, 0.])),
               ("rain net 0-1", np.array([0, 0, 1, 1.]))):
    add("T", "lag model + state linear trends", lab, y, X, g, K, w)

# ---- H: humid heat ----
for lab, cols in (("wet-bulb alone (+rain)", ["TW", "R"]), ("wet-bulb + tmax anomaly (+rain)", ["TW", "T", "R"]),
                  ("relative humidity + tmax anomaly (+rain)", ["RH", "T", "R"])):
    y, X, g, K, _ = design(d, cols, "ly")
    for i, c in enumerate(cols):
        add("H", lab, c, y, X, g, K, unit(len(cols), i))
cols = ["TW", "TW_l1", "R", "R_l1"]
y, X, g, K, _ = design(d, cols, "ly")
add("H", "wet-bulb lag model", "wet-bulb same month", y, X, g, K, unit(4, 0))
add("H", "wet-bulb lag model", "wet-bulb next month", y, X, g, K, unit(4, 1))
add("H", "wet-bulb lag model", "wet-bulb net 0-1", y, X, g, K, np.array([1, 1, 0, 0.]))
print("tw-tmax anomaly correlation (within cell):",
      round(d.assign(TWd=d.TW - d.groupby("sc").TW.transform("mean")).dropna(subset=["TW"])[["TWd", "T"]].corr().iloc[0, 1], 3))

res = pd.DataFrame(rows)
res.to_csv(P / "outputs/strengthen_results.csv", index=False)
pd.set_option("display.width", 220)
print(res.round(3).to_string(index=False))

# ---- L: leave-one-state-out ----
loo = []
for s in sorted(d.state.unique()):
    y, X, g, K, _ = design(d[d.state != s], lagcols, "ly")
    b, V = ols(y, X, g, K)
    loo.append(dict(dropped=s, heat_same=100 * np.expm1(b[0]), heat_next=100 * np.expm1(b[1]),
                    heat_net=100 * np.expm1(b[0] + b[1]), rain_net=100 * np.expm1(b[2] + b[3]),
                    heat_next_p=float(2 * (1 - __import__("scipy.stats", fromlist=["norm"]).norm.cdf(abs(b[1] / np.sqrt(V[1, 1])))))))
loo = pd.DataFrame(loo); loo.to_csv(P / "outputs/strengthen_loo.csv", index=False)
print(loo.round(3).to_string(index=False))
print("LOO ranges:", {c: (round(loo[c].min(), 2), round(loo[c].max(), 2)) for c in ("heat_same", "heat_next", "heat_net", "rain_net")})

# ---- O: offset share from the Bayesian posterior ----
dr = np.load(P / "outputs/bayes_hier_draws.npz")
MB = dr["mu_beta"]; b0, b1 = MB[:, 0], MB[:, 1]
off = pd.DataFrame([dict(quantity="offset share -B1/B0 (draws with B0>0)", median=np.median((-b1 / b0)[b0 > 0]),
                         lo=np.percentile((-b1 / b0)[b0 > 0], 2.5), hi=np.percentile((-b1 / b0)[b0 > 0], 97.5)),
                    dict(quantity="P(B0 > 0)", median=float((b0 > 0).mean())),
                    dict(quantity="P(B1 < 0)", median=float((b1 < 0).mean())),
                    dict(quantity="P(net < same-month), i.e. P(B1 < 0)", median=float((b0 + b1 < b0).mean())),
                    dict(quantity="P(offset > 50%)", median=float(((-b1) > 0.5 * b0)[b0 > 0].mean() * (b0 > 0).mean())),
                    dict(quantity="P(net heat > 0)", median=float((b0 + b1 > 0).mean()))])
off.to_csv(P / "outputs/strengthen_offset.csv", index=False)
print(off.round(3).to_string(index=False))
