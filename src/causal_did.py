"""Difference-in-differences on SYNTHETIC data, including a case where it should NOT be trusted.

Story: a free-shipping / loyalty programme launched on 1 Jun 2026 in 12 of 24 cities (not randomised:
launch cities are bigger, with higher baseline orders). Outcome = orders per customer-month.
Scenario A: parallel trends hold. Scenario B: launch cities were already growing faster.
"""
import os, json
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
MONTHS = pd.date_range("2025-10-01", periods=12, freq="MS")
LAUNCH = 8            # month index of 2026-06
TAU = 0.10            # TRUE effect on the log scale (about +10.5% orders)


def simulate_panel(seed, differential_trend=0.0, n_cities=24, per_city=250, tau=TAU):
    rng = np.random.RandomState(seed)
    treated_city = np.arange(n_cities) < n_cities // 2
    city_eff = rng.normal(0, .15, n_cities) + .25 * treated_city      # launch cities are bigger
    city_month = rng.normal(0, .05, (n_cities, len(MONTHS)))           # city-level shocks
    city = np.repeat(np.arange(n_cities), per_city)
    cust_eff = rng.normal(np.log(.45), .5, len(city))
    rows = []
    for t in range(len(MONTHS)):
        season = .15 * np.sin(2 * np.pi * t / 12)
        log0 = (cust_eff + city_eff[city] + .01 * t + season
                + differential_trend * t * treated_city[city] + city_month[city, t])
        treated = treated_city[city].astype(int)
        log1 = log0 + tau * treated * (t >= LAUNCH)
        mu0, mu1 = np.exp(log0), np.exp(log1)
        rows.append(pd.DataFrame({"city": city, "t": t, "treated": treated,
                                  "y": rng.poisson(mu1), "mu0": mu0, "mu1": mu1}))
    df = pd.concat(rows, ignore_index=True)
    df["post"] = (df.t >= LAUNCH).astype(int)
    df["did"] = df.treated * df.post
    return df


def twfe(df, term="did"):
    m = smf.ols(f"y ~ {term} + C(city) + C(t)", df).fit(cov_type="cluster", cov_kwds={"groups": df.city})
    lo, hi = m.conf_int().loc[term]
    return m.params[term], lo, hi, m.pvalues[term]


def event_study(df):
    cols = []
    for k in range(len(MONTHS)):
        if k == LAUNCH - 1:
            continue                      # reference month: last pre-launch month
        df[f"e{k}"] = df.treated * (df.t == k)
        cols.append(f"e{k}")
    m = smf.ols("y ~ " + " + ".join(cols) + " + C(city) + C(t)", df).fit(
        cov_type="cluster", cov_kwds={"groups": df.city})
    ci = m.conf_int()
    ks = [int(c[1:]) for c in cols]
    est = pd.DataFrame({"rel_month": np.array(ks) - LAUNCH, "coef": [m.params[c] for c in cols],
                        "lo": [ci.loc[c, 0] for c in cols], "hi": [ci.loc[c, 1] for c in cols]})
    pre = [c for c in cols if int(c[1:]) < LAUNCH]
    try:
        p_pre = float(m.wald_test(", ".join(f"{c} = 0" for c in pre), scalar=True).pvalue)
    except Exception:
        p_pre = float("nan")
    return est, p_pre


def analyse(name, df):
    post, pre = df[df.post == 1], df[df.post == 0]
    true_att = (df[(df.treated == 1) & (df.post == 1)].mu1 - df[(df.treated == 1) & (df.post == 1)].mu0).mean()
    naive_post = post[post.treated == 1].y.mean() - post[post.treated == 0].y.mean()
    naive_prepost = post[post.treated == 1].y.mean() - pre[pre.treated == 1].y.mean()
    b, lo, hi, p = twfe(df)
    # placebo: pre-period only, pretend launch was at month 4
    d0 = pre.copy(); d0["fake"] = d0.treated * (d0.t >= 4)
    pb, plo, phi, pp = twfe(d0, "fake")
    est, p_pre = event_study(df.copy())
    return {"scenario": name, "true effect": true_att, "naive: treated vs control (post)": naive_post,
            "naive: treated before/after": naive_prepost, "DiD estimate": b, "DiD 95% CI": f"{lo:+.3f} to {hi:+.3f}",
            "placebo estimate": pb, "pre-trend test p": p_pre}, est


def main():
    os.makedirs(FIG, exist_ok=True)
    A = simulate_panel(11, 0.0)
    B = simulate_panel(12, 0.02)
    ra, ea = analyse("A: parallel trends hold", A)
    rb, eb = analyse("B: launch cities already trending up", B)
    tbl = pd.DataFrame([ra, rb])

    fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for a, e, ttl in [(ax[0], ea, "A: parallel trends hold"), (ax[1], eb, "B: pre-trend violated")]:
        a.errorbar(e.rel_month, e.coef, yerr=[e.coef - e.lo, e.hi - e.coef], fmt="o", capsize=3)
        a.axhline(0, color="k", lw=.8); a.axvline(-.5, color="r", ls="--", lw=.8)
        a.set_title(ttl); a.set_xlabel("Months relative to launch")
    ax[0].set_ylabel("Treated minus control (orders/customer-month)")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "did_event_study.png"), dpi=130); plt.close()

    json.dump({"A": {k: (v if isinstance(v, str) else float(v)) for k, v in ra.items() if k != "scenario"},
               "B": {k: (v if isinstance(v, str) else float(v)) for k, v in rb.items() if k != "scenario"}},
              open(os.path.join(ROOT, "results_did.json"), "w"), indent=2)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(tbl.round(3).T)

    import churn as C
    t = tbl.copy()
    for c in t.columns:
        if c not in ("scenario", "DiD 95% CI"):
            t[c] = t[c].astype(float)
    md = f"""## 3. Causal impact with difference-in-differences

A free-shipping / loyalty programme launched on 1 Jun 2026 in 12 of 24 synthetic cities. Launch was **not randomised**: launch cities are bigger, with higher baseline orders. Outcome = orders per customer-month (6,000 customers, Oct 2025 to Sep 2026). The true effect is known because I planted it: +{TAU:.2f} on the log scale, about +{(np.exp(TAU)-1)*100:.1f}% orders.

### Estimates (orders per customer-month; two-way fixed effects, standard errors clustered by city)
{C.md(t)}

![event study](figures/did_event_study.png)

### How to read it
- Comparing launch and non-launch cities after launch is biased, because launch cities were already larger. A before/after of launch cities alone is biased by the common time trend.
- **Scenario A:** the pre-launch event-study points sit near zero (pre-trend test p = {ra['pre-trend test p']:.2f}) and the placebo estimate is near zero, so the DiD estimate of {ra['DiD estimate']:+.3f} (95% CI {ra['DiD 95% CI']}) covers the true {ra['true effect']:+.3f}.
- **Scenario B:** launch cities were already trending up. The pre-launch points slope upward (pre-trend test p = {rb['pre-trend test p']:.3f}), and DiD returns {rb['DiD estimate']:+.3f} (95% CI {rb['DiD 95% CI']}), which misses the true {rb['true effect']:+.3f}. This is the case where DiD should **not** be trusted: the parallel-trends assumption fails and the estimate is confounded.

### When not to use it
Check pre-trends before reading any DiD number. If they diverge, or the placebo fails, don't report the estimate as causal. Options are synthetic control or matching on pre-period behaviour, or a randomised rollout next time. Matching and propensity-score methods only adjust for what is observed, so they cannot fix unobserved differences between launch and non-launch cities.

### Limits
Synthetic data with a planted effect. With 24 cities, clustered standard errors are approximate; real work should use a wild-cluster bootstrap or similar. Orders are modelled linearly in levels here for readability. The data were generated with percentage effects and launch cities have higher baselines, so additive parallel trends holds only approximately; a Poisson model (used in module 4's power simulation) estimates the percentage effect directly and is the better choice for real work.
"""
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    open(os.path.join(ROOT, "reports", "03_causal.md"), "w").write(md)


if __name__ == "__main__":
    main()
