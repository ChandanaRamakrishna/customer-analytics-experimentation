"""Response / cross-sell propensity on SYNTHETIC data, with a randomised holdout.

Each campaign emails a cross-sell offer to a random 50% of eligible customers
(the other 50% are a holdout). Outcome = bought the cross-sell item within 14 days.
Train on the 1 Jun campaign, test on the 1 Sep campaign (time-based, same as churn).
Key point: a high PROPENSITY to buy is not the same as a high INCREMENTAL effect of the offer.
"""
import os, json, sqlite3
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
import churn as C

SEED = 7
COST_PER_SEND = 8.0          # ASSUMPTION
MARGIN_PER_PURCHASE = 200.0  # ASSUMPTION: margin on one cross-sell purchase
WINDOW_DAYS = 14


def simulate_campaign(df, seed):
    rng = np.random.RandomState(seed)
    n = len(df)
    ch = df.channel.map({"email": .35, "referral": .2, "organic": 0, "search": 0, "paid_social": -.25}).values
    dev = df.device.map({"desktop": .2, "tablet": 0, "mobile": 0}).values
    logit = (-2.6 + .55 * np.log1p(df.order_count.values) + .25 * (df.aov.values - 700) / 450
             - .012 * np.minimum(df.days_since_last.values, 90) + ch + dev + rng.normal(0, .6, n))
    # the offer works best on lapsing customers; frequent recent buyers would buy anyway
    delta = np.where(df.days_since_last.values > 30, 1.0, 0.0)
    p0, p1 = C.sigmoid(logit), C.sigmoid(logit + delta)
    u = rng.rand(n)
    sent = rng.rand(n) < .5
    resp = np.where(sent, u < p1, u < p0).astype(int)
    return sent.astype(int), resp


def two_prop(a_hits, a_n, b_hits, b_n):
    pa, pb = a_hits / a_n, b_hits / b_n
    se = np.sqrt(pa * (1 - pa) / a_n + pb * (1 - pb) / b_n)
    return pa - pb, pa - pb - 1.96 * se, pa - pb + 1.96 * se


def main():
    os.makedirs(C.FIG, exist_ok=True)
    customers, orders = C.load_data()
    tr = C.build(customers, orders, C.CUTOFF_A).drop(columns="churn")
    te = C.build(customers, orders, C.CUTOFF_B).drop(columns="churn")
    tr["sent"], tr["resp"] = simulate_campaign(tr, SEED)
    te["sent"], te["resp"] = simulate_campaign(te, SEED + 1)
    con = sqlite3.connect(C.DB)
    pd.concat([tr.assign(campaign_date=C.CUTOFF_A), te.assign(campaign_date=C.CUTOFF_B)])[
        ["campaign_date", "sent", "resp"]].reset_index().to_sql("campaigns", con, if_exists="replace", index=False)
    con.close()

    # 1) Randomised campaign result (causal, because assignment was random)
    s, h = te[te.sent == 1], te[te.sent == 0]
    ate, lo, hi = two_prop(s.resp.sum(), len(s), h.resp.sum(), len(h))
    overall = pd.DataFrame([{"group": "Sent offer", "customers": len(s), "response rate": s.resp.mean()},
                            {"group": "Holdout", "customers": len(h), "response rate": h.resp.mean()}])

    # 2) Propensity model: trained on recipients of the first campaign only
    trs = tr[tr.sent == 1]
    Xtr, ytr = trs[C.FEATS], trs.resp.values
    lr = Pipeline([("prep", C.preprocessor()), ("m", LogisticRegression(max_iter=1000))]).fit(Xtr, ytr)
    gb = Pipeline([("prep", C.preprocessor()),
                   ("m", HistGradientBoostingClassifier(max_depth=3, learning_rate=.05, max_iter=150,
                                                        random_state=SEED))]).fit(Xtr, ytr)
    Xs, ys = s[C.FEATS], s.resp.values
    scores = {"Baseline (order count)": Xs.order_count.values.astype(float),
              "Logistic regression": lr.predict_proba(Xs)[:, 1],
              "Gradient boosting": gb.predict_proba(Xs)[:, 1]}
    res = pd.DataFrame({k: C.metrics(ys, v) for k, v in scores.items()}).T
    best = max(["Logistic regression", "Gradient boosting"], key=lambda k: res.loc[k, "PR-AUC"])
    model = lr if best == "Logistic regression" else gb
    ece = C.ece(ys, scores[best])

    # 3) Propensity is not incrementality: score everyone, split into quintiles, use the holdout
    te["score"] = model.predict_proba(te[C.FEATS])[:, 1]
    te["quintile"] = pd.qcut(te.score.rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)  # 1 = highest
    rows = []
    for q, g in te.groupby("quintile"):
        a, b = g[g.sent == 1], g[g.sent == 0]
        d, l, u = two_prop(a.resp.sum(), len(a), b.resp.sum(), len(b))
        rows.append({"propensity quintile (1=highest)": q, "sent rate": a.resp.mean(), "holdout rate": b.resp.mean(),
                     "incremental (pp)": d * 100, "95% CI low": l * 100, "95% CI high": u * 100})
    quint = pd.DataFrame(rows)

    # 4) Unit economics (ASSUMPTIONS): naive = count all purchases, incremental = count only lift over holdout
    def strat(name, mask):
        g = te[mask]
        a, b = g[g.sent == 1], g[g.sent == 0]
        n = len(g)
        naive = g.resp.mean() * n * MARGIN_PER_PURCHASE - n * COST_PER_SEND if n else 0.0
        inc_rate = (a.resp.mean() - b.resp.mean()) if n and len(a) and len(b) else 0.0
        inc = inc_rate * n * MARGIN_PER_PURCHASE - n * COST_PER_SEND if n else 0.0
        return {"strategy": name, "customers": n, "naive profit": naive, "incremental profit": inc}
    econ = pd.DataFrame([strat("Offer to top 20% by propensity", te.quintile == 1),
                         strat("Offer to top 80% (skip lowest quintile)", te.quintile <= 4),
                         strat("Offer to bottom 40% by propensity", te.quintile >= 4),
                         strat("Offer to everyone", te.quintile > 0),
                         strat("Offer to no one", te.quintile < 0)])

    # plots
    plt.figure(figsize=(5.8, 4.5))
    x = quint["propensity quintile (1=highest)"]
    plt.bar(x - .2, quint["sent rate"] * 100, .4, label="Sent offer")
    plt.bar(x + .2, quint["holdout rate"] * 100, .4, label="Holdout")
    plt.xlabel("Propensity quintile (1 = highest)"); plt.ylabel("Purchase rate (%)")
    plt.title("Propensity vs incremental effect"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(C.FIG, "response_quintiles.png"), dpi=130); plt.close()

    out = {"overall_incremental_pp": ate * 100, "ci": [lo * 100, hi * 100], "best_model": best}
    json.dump(out, open(os.path.join(C.ROOT, "results_response.json"), "w"), indent=2)
    print(res.round(3)); print(overall); print(quint.round(3)); print(econ.round(0)); print(out)

    top, bot = quint.iloc[0], quint.iloc[-1]
    lowest_note = ("the offer has no detectable effect on the least likely buyers" if bot["95% CI low"] <= 0
                   else "the offer still moves even the least likely buyers")
    best_row = econ.loc[econ["incremental profit"].idxmax()]
    ratio = econ.iloc[0]["naive profit"] / max(econ.iloc[0]["incremental profit"], 1)
    md = f"""## 2. Response / cross-sell propensity (randomised campaign)

Synthetic campaigns email a cross-sell offer to a random 50% of eligible customers; the other 50% are a holdout. Outcome = bought the cross-sell item within {WINDOW_DAYS} days. Train on the {C.CUTOFF_A} campaign recipients, test on the {C.CUTOFF_B} campaign. Features are the same pre-cutoff features as the churn model.

### Campaign result (causal, because assignment was random)
{C.md(overall)}

Incremental response: **{ate*100:+.2f} pp** (95% CI {lo*100:+.2f} to {hi*100:+.2f}).

### Propensity model (recipients of the test campaign)
{C.md(res.reset_index().rename(columns={'index': 'model'}))}

Best model: **{best}** (calibration error ECE {ece:.3f}).

### Propensity vs incrementality
{C.md(quint.assign(**{'propensity quintile (1=highest)': quint['propensity quintile (1=highest)'].astype(int).astype(str)}))}

![quintiles](figures/response_quintiles.png)

Propensity ranks who is likely to buy; the holdout shows how much of that the offer caused. Here the offer adds {top['incremental (pp)']:+.1f} pp in the highest-propensity quintile and {bot['incremental (pp)']:+.1f} pp (95% CI {bot['95% CI low']:+.1f} to {bot['95% CI high']:+.1f}) in the lowest, so {lowest_note}. In real data propensity and incrementality can diverge much more, which is the case for an uplift model (predicting treated minus untreated outcomes) once a randomised holdout exists.

### Unit economics (ASSUMPTIONS: cost per send {COST_PER_SEND:.0f}, margin per purchase {MARGIN_PER_PURCHASE:.0f})
{C.md(econ, '{:,.0f}')}

"Naive profit" counts every purchase by offered customers; "incremental profit" counts only the lift over the holdout. For the top 20% the naive view overstates profit about {ratio:.0f}x. Best strategy on the incremental view: **{best_row['strategy']}**.

### Limits
Synthetic data and planted effects: the model recovers the rules I wrote, not real behaviour. Quintile-level incremental estimates have wide confidence intervals; treat them as direction, not precision. The "top 80%" strategy was picked after seeing this test campaign, so it would need confirming on a new one. No real campaign was run.
"""
    os.makedirs(os.path.join(C.ROOT, "reports"), exist_ok=True)
    open(os.path.join(C.ROOT, "reports", "02_response.md"), "w").write(md)


if __name__ == "__main__":
    main()
