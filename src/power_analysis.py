"""Power and sample-size planning for the three modules (alpha 0.05 two-sided, power 80%)."""
import os, json, sqlite3
import numpy as np, pandas as pd
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize
import statsmodels.api as sm
import statsmodels.formula.api as smf
import churn as base
import causal_did as D

ALPHA, POWER = .05, .80
pw = NormalIndPower()


def n_per_arm(p0, p1):
    es = abs(proportion_effectsize(p1, p0))
    return int(np.ceil(pw.solve_power(effect_size=es, alpha=ALPHA, power=POWER, ratio=1)))


def power_at(p0, p1, n):
    return float(pw.power(effect_size=abs(proportion_effectsize(p1, p0)), nobs1=n, alpha=ALPHA, ratio=1))


def mde_pp(p0, n):
    """Smallest absolute rise over p0 detectable with n per arm."""
    h = pw.solve_power(effect_size=None, nobs1=n, alpha=ALPHA, power=POWER, ratio=1)
    p1 = np.sin((h + 2 * np.arcsin(np.sqrt(p0))) / 2) ** 2
    return float((p1 - p0) * 100)


def did_power(n_cities, tau, n_sims, seed0):
    hits = 0
    for i in range(n_sims):
        df = D.simulate_panel(seed0 + i, 0.0, n_cities=n_cities, per_city=250, tau=tau)
        d = df.groupby(["city", "t"], as_index=False).agg(y=("y", "sum"), did=("did", "first"))
        m = smf.glm("y ~ did + C(city) + C(t)", d, family=sm.families.Poisson()).fit(
            cov_type="cluster", cov_kwds={"groups": d.city})
        hits += m.pvalues["did"] < ALPHA
    return hits / n_sims


def main():
    con = sqlite3.connect(base.DB)
    cp = pd.read_sql("SELECT * FROM campaigns WHERE campaign_date = ?", con, params=[base.CUTOFF_B])
    con.close()
    hold = cp[cp.sent == 0]
    p0, n_hold = hold.resp.mean(), len(hold)
    ch = json.load(open(os.path.join(base.ROOT, "results.json")))

    # A) response campaign: size of the holdout
    sizes = pd.DataFrame([{"lift to detect (pp)": d, "customers per arm": n_per_arm(p0, p0 + d / 100)}
                          for d in [1, 2, 3, 5]])
    mde = pd.DataFrame([{"customers per arm": n, "min detectable lift (pp)": mde_pp(p0, n)}
                        for n in [500, 1000, 2000, 4500, n_hold]])
    q_n = n_hold // 5
    q_pow = pd.DataFrame([{"test": f"one propensity quintile ({q_n:,} per arm)", "true lift (pp)": d,
                           "power": power_at(.10, .10 + d / 100, q_n)} for d in [2, 5]]
                         + [{"test": f"whole campaign ({n_hold:,} per arm)", "true lift (pp)": 5,
                             "power": power_at(p0, p0 + .05, n_hold)}])

    # B) churn-retention campaign: holdout needed to prove the assumed save rate
    p_churn = ch["precision_top20"]
    rows = []
    for save in [.05, .10, .15]:
        red = p_churn * save
        n = n_per_arm(p_churn, p_churn - red)
        rows.append({"assumed save rate": f"{save:.0%}", "churn in targeted group": f"{p_churn:.0%}",
                     "churn falls by (pp)": red * 100, "customers per arm": n, "total to contact/hold": 2 * n})
    churn_tbl = pd.DataFrame(rows)
    avail = int(.2 * ch["n_test"])

    # C) diff-in-diff power by simulation
    n_sims = 60
    grid = []
    for tau in [0.0, 0.05, 0.10]:
        row = {"true effect (log)": tau}
        for nc in [12, 24, 48]:
            row[f"{nc} cities"] = did_power(nc, tau, n_sims, 1000 + int(tau * 1000) + nc)
        grid.append(row)
    did_tbl = pd.DataFrame(grid)
    print(sizes, mde, q_pow, churn_tbl, did_tbl, sep="\n\n")

    json.dump({"holdout_rate": float(p0), "holdout_n": int(n_hold)},
              open(os.path.join(base.ROOT, "results_power.json"), "w"), indent=2)
    enough = "is" if avail >= churn_tbl.iloc[1]["total to contact/hold"] else "is not"
    md = f"""## 4. Power and sample-size planning

Settings: significance level {ALPHA}, power {POWER:.0%}, two-sided tests, equal-sized arms. Power means the chance of detecting an effect that really exists.

### A. Response campaign: how big must the holdout be?
Baseline purchase rate in the holdout: {p0:.1%} ({n_hold:,} customers).

{base.md(sizes.astype(object).map(lambda v: f'{int(v):,}'))}

{base.md(mde.assign(**{'customers per arm': mde['customers per arm'].map(lambda v: f'{int(v):,}'), 'min detectable lift (pp)': mde['min detectable lift (pp)'].map(lambda v: f'{v:.1f}')}))}

{base.md(q_pow)}

The whole campaign had ample power for a lift near 5 pp, but one quintile has less data, which is why the lowest-quintile result earlier was inconclusive. Plan holdouts for the smallest segment you intend to read, not just the total.

### B. Churn-retention campaign: holdout needed to prove the assumed save rate
Among the targeted top 20%, {p_churn:.0%} churn. A campaign that saves a share of those churners lowers that rate (assumptions, not measurements).

{base.md(churn_tbl.assign(**{'churn falls by (pp)': churn_tbl['churn falls by (pp)'].map(lambda v: f'{v:.1f}'), 'customers per arm': churn_tbl['customers per arm'].map(lambda v: f'{v:,}'), 'total to contact/hold': churn_tbl['total to contact/hold'].map(lambda v: f'{v:,}')}))}

The test cutoff has about {avail:,} customers in the top 20%, which {enough} enough for a 10% save rate if all of them were split into two arms. A small assumed effect needs a large test, so decide up front whether the expected profit justifies running it.

### C. Difference-in-differences: power by simulation ({n_sims} simulated panels per cell)
Share of simulations with p < {ALPHA} (Poisson regression on city-month order counts with city and month fixed effects, standard errors clustered by city; the effect is on the log scale, so it matches how the data were generated). Row 0.00 is the false-positive rate and should be near {ALPHA}.

{base.md(did_tbl, '{:.2f}')}

Power rises with the number of cities, because cities are the unit of clustering: a small effect (0.05) is missed most of the time with 12 cities. Check the false-positive row too, since few clusters make standard errors unreliable in either direction.

### Limits
Normal-approximation formulas assume independent customers and a fixed baseline rate. Real campaigns have drift and repeated contacts. A linear model on order levels would be biased here because launch cities have higher baselines (a common percentage trend is a bigger absolute change in bigger cities), which is why this simulation uses a Poisson model. Simulation counts are small ({n_sims} per cell), so read the DiD grid as rough, with noise of a few points.
"""
    os.makedirs(os.path.join(base.ROOT, "reports"), exist_ok=True)
    open(os.path.join(base.ROOT, "reports", "04_power.md"), "w").write(md)


if __name__ == "__main__":
    main()
