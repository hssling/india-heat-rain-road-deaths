"""Recompute every number reported in the paper from data/ and outputs/; exit 1 on any failure.
Tolerances: 0.0051 for 2-decimal percentages; 0.5% relative for death counts (posterior medians)."""
import json, pathlib, sys
import numpy as np, pandas as pd
R = pathlib.Path(__file__).resolve().parent
E = json.loads((R / "results/expected_key_results.json").read_text())
fails, n = [], 0
def check(name, got, want, tol):
    global n; n += 1; ok = abs(got - want) <= tol
    print(f"{'PASS' if ok else 'FAIL'}  {name:70s} got {got:+.4f}  expected {want:+.4f}")
    if not ok: fails.append(name)
fe = pd.read_csv(R / "outputs/fe_results.csv"); fe.index = fe.analysis + "|" + fe.term
for k, (m, lo, hi) in E["fe"].items():
    for lab, col, w in (("est", "pct", m), ("lo", "lo", lo), ("hi", "hi", hi)): check(f"FE {k} {lab}", fe.loc[k, col], w, 0.0051)
check("FE sample state-months", fe.loc["A joint heat+rain (deaths)|T", "n"], E["sample"]["state_months"], 0)
pp = pd.read_csv(R / "outputs/ppml_results.csv"); pp.index = pp.model + "|" + pp.term
for k, (m, lo, hi) in E["ppml"].items():
    for lab, col, w in (("est", "pct", m), ("lo", "lo", lo), ("hi", "hi", hi)): check(f"PPML {k} {lab}", pp.loc[k, col], w, 0.0051)
z = np.load(R / "outputs/bayes_hier_draws.npz", allow_pickle=True)   # our own output (string array of state names)
MB = z["mu_beta"]; pc = lambda v: np.percentile(100 * np.expm1(v), [50, 2.5, 97.5])
for k, v in (("heat same", MB[:, 0]), ("heat next", MB[:, 1]), ("heat net", MB[:, 0] + MB[:, 1]), ("rain net", MB[:, 2] + MB[:, 3])):
    for lab, g, w in zip(("median", "lo", "hi"), pc(v), E["bayes_national"][k]): check(f"Bayes {k} {lab} (from draws)", g, w, 0.0051)
for k, v in (("naive", MB[:, 0] * 2), ("aware", (MB[:, 0] + MB[:, 1]) * 2)):
    for lab, g, w in zip(("median", "lo", "hi"), pc(v), E["bayes_projection_2C"][k]): check(f"Bayes +2C {k} {lab}", g, w, 0.0051)
check("Bayes states in model", len(z["states"]), E["sample"]["states"], 0)
sm = pd.read_csv(R / "outputs/bayes_hier_summary.csv").set_index("quantity")
Q = {"same-month excess": "deaths 2014-2024, heat: same-month excess from above-normal months",
     "next-month deficit": "deaths 2014-2024, heat: next-month deficit after above-normal months",
     "net toll": "deaths 2014-2024, hot months: net toll (same-month excess minus next-month deficit)",
     "offset pct": "deaths 2014-2024, hot months: % of same-month excess offset next month"}
for k, q in Q.items():   # manuscript rounds counts to 10 and the share to 1 point
    for lab, col, w in zip(("median", "lo", "hi"), ("median", "lo", "hi"), E["bayes_accounting"][k]):
        check(f"Bayes accounting {k} {lab}", sm.loc[q, col], w, 0.51 if k == "offset pct" else 5.01)
for k in ("rain same", "rain next"):
    v = MB[:, 2] if k == "rain same" else MB[:, 3]
    for lab, g, w in zip(("median", "lo", "hi"), pc(v), E["bayes_national"][k]): check(f"Bayes {k} {lab}", g, w, 0.0051)
wx = pd.read_csv(R / "data/state_month_weather_1991_2024.csv")
check("weather units", wx.state.nunique(), E["sample"]["weather_units"], 0)
deaths = pd.read_csv(R / "data/rai_state_month_2014_2024.csv")
check("weather covers every death-panel unit", len(set(deaths.state) - set(wx.state)), 0, 0)
d = deaths[~pd.to_datetime(deaths.date).dt.strftime("%Y-%m").isin({f"{y}-{m:02d}" for y, ms in ((2020, range(3, 7)), (2021, range(4, 7))) for m in ms})]
big = d.groupby("state").killed.mean().pipe(lambda s: s[s >= 50].index)
check("share of deaths in the 22 analysed states (%)", round(100 * d[d.state.isin(big)].killed.sum() / d.killed.sum(), 1), E["share_of_deaths_in_22_states_pct"], 0.051)
ps = pd.read_csv(R / "outputs/bayes_prior_sensitivity.csv"); ps.index = ps.prior + "|" + ps.quantity
for k, w in E["bayes_prior_sensitivity"].items():
    check(f"Prior sensitivity {k} median", ps.loc[k, "median"], w[0], 0.0051)
sr = pd.read_csv(R / "outputs/strengthen_results.csv"); sr.index = sr.block + "|" + sr.analysis + "|" + sr.term
for k, w in E["strengthen"].items():
    check(f"Strengthen {k} est", sr.loc[k, "pct"], w[0], 0.0051)
    if len(w) > 1: check(f"Strengthen {k} wild-bootstrap p", sr.loc[k, "p_wild"], w[1], 0.0051)
lo = pd.read_csv(R / "outputs/strengthen_loo.csv")
for c in ("heat_same", "heat_next", "heat_net"):
    check(f"LOO {c} min", lo[c].min(), E["loo_ranges"][c][0], 0.0051); check(f"LOO {c} max", lo[c].max(), E["loo_ranges"][c][1], 0.0051)
check("LOO max p (next-month heat) <= reported", min(lo.heat_next_p.max(), E["loo_ranges"]["max_next_p"] + 0.0005), lo.heat_next_p.max(), 0)
for pr in ("base", "wide", "vague"):
    dg = ps.loc[f"{pr}|diagnostics: max r_hat / min n_eff / divergences"]
    check(f"Prior sensitivity {pr}: max R-hat <= 1.01", min(dg["median"], 1.01), dg["median"], 0)
    check(f"Prior sensitivity {pr}: divergent transitions", dg["hi"], 0, 0)
for q, v in (("heat net 0-1", MB[:, 0] + MB[:, 1]), ("rain net 0-1", MB[:, 2] + MB[:, 3])):
    check(f"Prior sensitivity base run reproduces main draws: {q}", ps.loc[f"base|{q}", "median"], pc(v)[0], 0.0051)
print(f"\n{n - len(fails)}/{n} checks passed"); sys.exit(1 if fails else 0)
