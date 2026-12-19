"""30-day repeat-purchase churn model on SYNTHETIC retail data.

Run:  python src/churn.py            (generates data if retail.db is missing)
Data source: SQLite retail.db with tables
    customers(customer_id, signup_date, channel, device)
    orders(order_id, customer_id, order_date, amount, checkout_problem)
If your Retail Growth DB uses different column names, edit load_data() only.
"""
import json, os, re, sqlite3, sys, warnings
warnings.filterwarnings("ignore", message="Could not find the number of physical cores")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))  # silences a Windows joblib warning
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.inspection import permutation_importance

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB = os.path.join(ROOT, "retail.db")
FIG = os.path.join(ROOT, "figures")
SEED = 42
START, END = pd.Timestamp("2025-10-01"), pd.Timestamp("2026-10-01")  # END exclusive
CUTOFF_A, CUTOFF_B = "2026-06-01", "2026-09-01"
HORIZON = 30
# Unit-economics ASSUMPTIONS (not measured)
COST_PER_CONTACT, MARGIN_PER_RETAINED, SAVE_RATE = 20.0, 300.0, 0.10

NUM = ["days_since_last", "order_count", "aov", "days_since_signup"]
CAT = ["channel", "device"]
BIN = ["checkout_problem"]
FEATS = NUM + CAT + BIN


# ----------------------------------------------------------------- Step 0/1
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate_data(n=20000):
    """Churn is NOT one rule. After every order a customer may lapse for good;
    the dormancy chance combines channel, device, a checkout problem on that order,
    how many orders they've made, and per-customer random noise. Gaps between
    orders are random too. Late signups skew to paid social (a built-in drift)."""
    np.random.seed(SEED)
    span = (END - START).days
    signup_off = np.random.randint(0, span - 1, n)
    channels = np.array(["email", "organic", "paid_social", "search", "referral"])
    p_early = [.20, .25, .25, .20, .10]
    p_late = [.17, .17, .40, .18, .08]          # after mid-June: more paid social
    late = signup_off > (pd.Timestamp("2026-06-15") - START).days
    ch = np.where(late, np.random.choice(channels, n, p=p_late),
                  np.random.choice(channels, n, p=p_early))
    dev = np.random.choice(["mobile", "desktop", "tablet"], n, p=[.60, .35, .05])
    ch_lapse = {"email": -.5, "organic": 0, "paid_social": .5, "search": .1, "referral": -.3}
    ch_gap = {"email": .8, "organic": 1.0, "paid_social": 1.25, "search": 1.0, "referral": .9}
    dev_lapse = {"mobile": .3, "desktop": -.2, "tablet": 0.0}
    cust_noise = np.random.normal(0, .5, n)
    gap_scale = np.random.lognormal(0, .35, n)

    rows = []
    oid = 0
    for c in range(n):
        t = signup_off[c] + np.random.exponential(3)
        k = 0
        while t < span:
            k += 1
            flag = int(np.random.rand() < .10)
            amount = round(float(np.random.lognormal(6.5, .6)), 2)
            rows.append((oid, c, START + pd.Timedelta(days=int(t)), amount, flag))
            oid += 1
            logit = (-1.6 + ch_lapse[ch[c]] + dev_lapse[dev[c]] + cust_noise[c]
                     + 1.0 * flag - .10 * min(k - 1, 8))
            if np.random.rand() < sigmoid(logit):      # goes dormant: long, random gap
                t += np.random.exponential(110) + 1
            else:
                t += np.random.exponential(25 * ch_gap[ch[c]] * gap_scale[c]) + 1
    customers = pd.DataFrame({"customer_id": np.arange(n),
                              "signup_date": START + pd.to_timedelta(signup_off, unit="D"),
                              "channel": ch, "device": dev})
    orders = pd.DataFrame(rows, columns=["order_id", "customer_id", "order_date",
                                         "amount", "checkout_problem"])
    return customers, orders


def load_data():
    if os.path.exists(DB):
        con = sqlite3.connect(DB)
        try:
            cu = pd.read_sql("SELECT * FROM customers", con, parse_dates=["signup_date"])
            od = pd.read_sql("SELECT * FROM orders", con, parse_dates=["order_date"])
            span = (od.order_date.max() - od.order_date.min()).days
            if span >= 270:
                print(f"Loaded {DB}: {len(cu)} customers, {len(od)} orders, {span} days")
                return cu, od
            print(f"Order dates span only {span} days (<270): regenerating")
        except Exception as e:
            print("Could not read existing DB, regenerating:", e)
        finally:
            con.close()
    cu, od = generate_data()
    con = sqlite3.connect(DB)
    cu.to_sql("customers", con, if_exists="replace", index=False)
    od.to_sql("orders", con, if_exists="replace", index=False)
    con.close()
    print(f"Generated synthetic data: {len(cu)} customers, {len(od)} orders -> {DB}")
    return cu, od


# ----------------------------------------------------------------- Step 2
def build(customers, orders, cutoff):
    cut = pd.Timestamp(cutoff)
    prior = orders[orders.order_date < cut]               # features: strictly before cutoff
    g = prior.groupby("customer_id").agg(last=("order_date", "max"),
                                         order_count=("order_id", "count"),
                                         aov=("amount", "mean"),
                                         checkout_problem=("checkout_problem", "max"))
    df = g.join(customers.set_index("customer_id"))       # only customers with a prior order
    df["days_since_last"] = (cut - df["last"]).dt.days
    df["days_since_signup"] = (cut - df["signup_date"]).dt.days
    future = orders[(orders.order_date >= cut) &
                    (orders.order_date < cut + pd.Timedelta(days=HORIZON))].customer_id.unique()
    df["churn"] = (~df.index.isin(future)).astype(int)    # label: no order in next 30 days
    return df[FEATS + ["churn"]]


# ----------------------------------------------------------------- Step 3/4
def preprocessor():
    return ColumnTransformer([("num", StandardScaler(), NUM),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
                              ("bin", "passthrough", BIN)])


def top_k(y, s, frac=.20):
    k = int(len(y) * frac)
    idx = np.argsort(-s)[:k]
    tp = y[idx].sum()
    return tp / k, tp / y.sum()


def metrics(y, s):
    p, r = top_k(y, s)
    return {"PR-AUC": average_precision_score(y, s), "ROC-AUC": roc_auc_score(y, s),
            "Precision@20%": p, "Recall@20%": r}


def ece(y, p, bins=10):
    frac, mean = calibration_curve(y, p, n_bins=bins, strategy="quantile")
    return float(np.mean(np.abs(frac - mean)))


def psi(a, b, bins=10):
    a, b = pd.Series(a), pd.Series(b)
    if not pd.api.types.is_numeric_dtype(a):
        cats = sorted(set(a) | set(b))
        pa = a.value_counts(normalize=True).reindex(cats).fillna(0)
        pb = b.value_counts(normalize=True).reindex(cats).fillna(0)
    else:
        edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        pa = pd.cut(a, edges).value_counts(normalize=True, sort=False)
        pb = pd.cut(b, edges).value_counts(normalize=True, sort=False)
    pa, pb = pa.clip(lower=1e-4), pb.clip(lower=1e-4)
    return float(((pb - pa) * np.log(pb / pa)).sum())


def md(df, floatfmt="{:.3f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, float) else str(v)
                                      for v in r) + " |")
    return "\n".join(out)


def main():
    os.makedirs(FIG, exist_ok=True)
    customers, orders = load_data()
    tr, te = build(customers, orders, CUTOFF_A), build(customers, orders, CUTOFF_B)
    Xtr, ytr, Xte, yte = tr[FEATS], tr.churn.values, te[FEATS], te.churn.values
    print(f"train n={len(tr)} churn={ytr.mean():.3f} | test n={len(te)} churn={yte.mean():.3f}")

    # models
    lr = Pipeline([("prep", preprocessor()), ("m", LogisticRegression(max_iter=1000))]).fit(Xtr, ytr)
    gb = Pipeline([("prep", preprocessor()),
                   ("m", HistGradientBoostingClassifier(max_depth=4, learning_rate=.05,
                                                        max_iter=250, random_state=SEED))]).fit(Xtr, ytr)
    scores = {"Rule baseline (days since last order)": Xte["days_since_last"].values.astype(float),
              "Logistic regression": lr.predict_proba(Xte)[:, 1],
              "Gradient boosting": gb.predict_proba(Xte)[:, 1]}
    res = pd.DataFrame({k: metrics(yte, v) for k, v in scores.items()}).T
    rule_pred = (Xte["days_since_last"] > 60).astype(int).values
    rule_prec = yte[rule_pred == 1].mean() if rule_pred.sum() else float("nan")
    rule_rec = yte[rule_pred == 1].sum() / yte.sum()
    print(res.round(3))
    print(f"60-day rule: flags {rule_pred.mean():.1%} of customers, precision {rule_prec:.3f}, recall {rule_rec:.3f}")

    # Step 5: calibration
    best_name = max(["Logistic regression", "Gradient boosting"], key=lambda k: res.loc[k, "PR-AUC"])
    best_model = lr if best_name == "Logistic regression" else gb
    p_raw = scores[best_name]
    cal = CalibratedClassifierCV(best_model, method="isotonic", cv=3).fit(Xtr, ytr)
    p_cal = cal.predict_proba(Xte)[:, 1]
    calib = {"Brier raw": brier_score_loss(yte, p_raw), "Brier calibrated": brier_score_loss(yte, p_cal),
             "ECE raw": ece(yte, p_raw), "ECE calibrated": ece(yte, p_cal)}
    print(best_name, {k: round(v, 4) for k, v in calib.items()})
    use_cal = calib["ECE calibrated"] < calib["ECE raw"]
    p_final = p_cal if use_cal else p_raw

    plt.figure(figsize=(5.5, 5))
    for lab, p in [(f"{best_name} (raw)", p_raw), (f"{best_name} (isotonic)", p_cal)]:
        f, m = calibration_curve(yte, p, n_bins=10, strategy="quantile")
        plt.plot(m, f, marker="o", label=lab)
    plt.plot([0, 1], [0, 1], "k--", label="perfect")
    plt.xlabel("Predicted churn rate"); plt.ylabel("Actual churn rate")
    plt.title("Calibration, test cutoff (10 bins)"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(FIG, "calibration.png"), dpi=130); plt.close()

    # interpretation
    names = [n.split("__")[1] for n in lr.named_steps["prep"].get_feature_names_out()]
    coefs = pd.Series(lr.named_steps["m"].coef_[0], index=names)
    perm = permutation_importance(gb, Xte, yte, scoring="average_precision",
                                  n_repeats=5, random_state=SEED)
    imp = pd.Series(perm.importances_mean, index=FEATS).sort_values(ascending=False)
    expected = {"days_since_last": "+", "order_count": "-", "checkout_problem": "+",
                "channel_paid_social": "+", "channel_email": "-",
                "device_mobile": "+", "device_desktop": "-"}
    coef_tbl = pd.DataFrame({"feature": list(expected),
                             "built-in effect on churn": list(expected.values()),
                             "LR coefficient": [float(coefs[f]) for f in expected]})
    coef_tbl["agrees"] = [("yes" if (c > 0) == (e == "+") else "NO")
                          for c, e in zip(coef_tbl["LR coefficient"], coef_tbl["built-in effect on churn"])]

    # lift / gain table
    d = pd.DataFrame({"y": yte, "p": p_final}).sort_values("p", ascending=False).reset_index(drop=True)
    d["decile"] = (np.arange(len(d)) * 10 // len(d)) + 1
    lift = d.groupby("decile").agg(customers=("y", "size"), churn_rate=("y", "mean"), churners=("y", "sum"))
    lift["lift"] = lift.churn_rate / yte.mean()
    lift["cum_churners_captured"] = lift.churners.cumsum() / yte.sum()
    lift = lift.reset_index()
    plt.figure(figsize=(5.5, 5))
    plt.plot(np.r_[0, lift.decile * 10], np.r_[0, lift.cum_churners_captured * 100], marker="o", label="model")
    plt.plot([0, 100], [0, 100], "k--", label="random")
    plt.xlabel("% of customers contacted (highest score first)"); plt.ylabel("% of churners captured")
    plt.title("Cumulative gain, test cutoff"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(FIG, "gain.png"), dpi=130); plt.close()

    # Step 6: unit economics (on test cutoff, assumptions stated above)
    n = len(yte)
    order = np.argsort(-p_final)
    thr = COST_PER_CONTACT / (SAVE_RATE * MARGIN_PER_RETAINED)

    def econ(mask, name):
        contacts, churners = int(mask.sum()), int(yte[mask].sum())
        profit = churners * SAVE_RATE * MARGIN_PER_RETAINED - contacts * COST_PER_CONTACT
        return {"strategy": name, "contacts": contacts, "churners reached": churners,
                "% of churners": churners / yte.sum() * 100, "cost": contacts * COST_PER_CONTACT,
                "expected profit": profit}
    top = np.zeros(n, bool); top[order[:int(.2 * n)]] = True
    econ_tbl = pd.DataFrame([econ(top, "Target top 20% by score"),
                             econ(np.ones(n, bool), "Target everyone"),
                             econ(np.zeros(n, bool), "Target no one"),
                             econ(p_final > thr, f"Target if score > {thr:.2f} (break-even)")])

    # Step 7: drift (cutoff A vs B)
    pa = (cal if use_cal else best_model).predict_proba(Xtr)[:, 1]
    drift = {"model score": psi(pa, p_final)}
    for f in ["days_since_last", "order_count", "aov", "channel"]:
        drift[f] = psi(Xtr[f].values, Xte[f].values)
    drift_tbl = pd.DataFrame({"item": list(drift), "PSI": list(drift.values())})
    drift_tbl["read"] = ["major shift (>0.25)" if v > .25 else "moderate (0.10-0.25)" if v > .10 else "stable (<0.10)"
                         for v in drift_tbl.PSI]

    # results + README
    out = {"n_train": len(tr), "n_test": n, "churn_train": float(ytr.mean()), "churn_test": float(yte.mean()),
           "best_model": best_name, "calibrated_used": bool(use_cal), "calib": calib,
           "precision_top20": float(res.loc[best_name, "Precision@20%"]), "recall_top20": float(res.loc[best_name, "Recall@20%"])}
    json.dump(out, open(os.path.join(ROOT, "results.json"), "w"), indent=2)
    print(coef_tbl.round(3)); print(imp.round(4)); print(lift.round(3)); print(econ_tbl.round(1)); print(drift_tbl.round(3))

    t20 = lift.cum_churners_captured[1]
    rec = econ_tbl.iloc[0]
    best_alt = econ_tbl.iloc[3]
    lift_disp = lift.copy()
    for _c in ['decile', 'customers', 'churners']:
        lift_disp[_c] = lift_disp[_c].astype(int).astype(str)
    res_md = md(res.reset_index().rename(columns={'index': 'model'}))
    imp_str = ', '.join(f'{k} {v:.3f}' for k, v in imp.items())
    econ_md = md(econ_tbl, '{:,.1f}')
    readme = f"""## 1. Churn model (30-day repeat purchase)

## Churn definition, cutoffs, features
- Churn = a customer who ordered before the cutoff and places **no order in the 30 days after it**.
- Train: cutoff **{CUTOFF_A}** (n={len(tr):,}, churn {ytr.mean():.1%}). Test: cutoff **{CUTOFF_B}** (n={n:,}, churn {yte.mean():.1%}). Features use only orders before the cutoff; no random split.
- Features: days since last order, order count, average order value, days since signup, channel, device, any checkout problem.

## How the synthetic data was generated (seed {SEED})
After every order a customer may go dormant (a long random gap, and they may still return). The dormancy chance = base + channel effect (paid social worse, email/referral better) + device effect (mobile worse) + checkout problem on that order (worse) - small credit per prior order + per-customer random noise. Gaps between orders are random and channel-dependent. Late signups skew to paid social, so a drift exists on purpose. No feature predicts perfectly.

## Results on the test cutoff
{res_md}

60-day rule as a hard yes/no: flags {rule_pred.mean():.1%} of customers, precision {rule_prec:.3f}, recall {rule_rec:.3f}.
Baseline PR-AUC/ROC-AUC use days since last order as the score.

## Calibration
Best model: **{best_name}**.

{md(pd.DataFrame([calib]).round(4))}

Isotonic calibration {'was used (lower ECE)' if use_cal else 'did not help, so the raw model is used'}. See `figures/calibration.png`.

![calibration](figures/calibration.png)

## Interpretation
{md(coef_tbl)}

Permutation importance (gradient boosting, PR-AUC drop): {imp_str}.

## Top 20% and lift
{md(lift_disp)}

Top 20% of scores captures **{t20*100:.1f}%** of churners (precision {res.loc[best_name,'Precision@20%']:.3f}). See `figures/gain.png`.

![gain](figures/gain.png)

## Unit economics (ASSUMPTIONS, not measured)
Cost per contact {COST_PER_CONTACT:.0f}, margin per retained customer {MARGIN_PER_RETAINED:.0f}, campaign saves {SAVE_RATE:.0%} of targeted churners.

{econ_md}

## Drift (PSI, cutoff A vs B; rule of thumb: >0.25 major)
{md(drift_tbl)}

Monitoring would track PSI and calibration over time.

## Recommendation
Target the top 20% by score: it catches {t20*100:.0f}% of churners at 20% of the contact cost, for expected profit of {rec['expected profit']:,.0f} under the stated assumptions. Compare with targeting everyone ({econ_tbl.iloc[1]['expected profit']:,.0f}) and the break-even rule ({best_alt['expected profit']:,.0f}). Re-run with your real cost and margin numbers; the winner depends on them.

## Limits
- Synthetic data; no campaign was run, so **no churn reduction can be claimed**. The save rate is an assumption.
- Proving real impact needs a randomised holdout group; size it with a power calculation on the assumed save rate (see section 4).

## Run
`pip install -r requirements.txt && python src/churn.py`
"""
    readme = readme.split("\n## Run")[0].rstrip() + "\n"
    readme = re.sub(r"^## (?!1\.)", "### ", readme, flags=re.M)
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    open(os.path.join(ROOT, "reports", "01_churn.md"), "w").write(readme)


if __name__ == "__main__":
    main()
