# Retail Customer Analytics: Churn, Response Targeting and Causal Impact

**All data is synthetic, so results show the method, not real performance.** Every effect in the data was planted by me (seed in the code), which lets each method be checked against a known answer.

| Module | Question | Methods |
|---|---|---|
| 1. Churn | Which customers will not buy again in the next 30 days? | Two-cutoff time split, rule baseline vs logistic regression vs gradient boosting, calibration, unit economics, PSI drift |
| 2. Response / cross-sell | Who should get a cross-sell offer, and did the offer work? | Propensity model, randomised holdout, incremental vs naive profit |
| 3. Causal impact | Did a non-randomised launch change orders? | Difference-in-differences, event study, placebo test, a failure case |
| 4. Power and sample size | How big must a holdout or test be to prove an effect? | Two-proportion power, minimum detectable effect, simulated DiD power |

## Run
```
pip install -r requirements.txt
python src/run_all.py
```
This regenerates `retail.db`, `results*.json`, `figures/` and this README. Or run `src/churn.py`, `src/response_propensity.py`, `src/causal_did.py` and `src/power_analysis.py` separately, then `src/make_readme.py`.

## 1. Churn model (30-day repeat purchase)

### Churn definition, cutoffs, features
- Churn = a customer who ordered before the cutoff and places **no order in the 30 days after it**.
- Train: cutoff **2026-06-01** (n=13,193, churn 48.9%). Test: cutoff **2026-09-01** (n=18,307, churn 49.1%). Features use only orders before the cutoff; no random split.
- Features: days since last order, order count, average order value, days since signup, channel, device, any checkout problem.

### How the synthetic data was generated (seed 42)
After every order a customer may go dormant (a long random gap, and they may still return). The dormancy chance = base + channel effect (paid social worse, email/referral better) + device effect (mobile worse) + checkout problem on that order (worse) - small credit per prior order + per-customer random noise. Gaps between orders are random and channel-dependent. Late signups skew to paid social, so a drift exists on purpose. No feature predicts perfectly.

### Results on the test cutoff
| model | PR-AUC | ROC-AUC | Precision@20% | Recall@20% |
|---|---|---|---|---|
| Rule baseline (days since last order) | 0.621 | 0.633 | 0.688 | 0.280 |
| Logistic regression | 0.632 | 0.655 | 0.691 | 0.281 |
| Gradient boosting | 0.628 | 0.653 | 0.686 | 0.279 |

60-day rule as a hard yes/no: flags 24.0% of customers, precision 0.674, recall 0.329.
Baseline PR-AUC/ROC-AUC use days since last order as the score.

### Calibration
Best model: **Logistic regression**.

| Brier raw | Brier calibrated | ECE raw | ECE calibrated |
|---|---|---|---|
| 0.233 | 0.233 | 0.021 | 0.018 |

Isotonic calibration was used (lower ECE). See `figures/calibration.png`.

![calibration](figures/calibration.png)

### Interpretation
| feature | built-in effect on churn | LR coefficient | agrees |
|---|---|---|---|
| days_since_last | + | 0.363 | yes |
| order_count | - | -0.303 | yes |
| checkout_problem | + | 0.136 | yes |
| channel_paid_social | + | 0.282 | yes |
| channel_email | - | -0.225 | yes |
| device_mobile | + | 0.069 | yes |
| device_desktop | - | -0.094 | yes |

Permutation importance (gradient boosting, PR-AUC drop): days_since_last 0.095, order_count 0.014, channel 0.010, days_since_signup 0.003, aov 0.001, device 0.000, checkout_problem -0.001.

### Top 20% and lift
| decile | customers | churn_rate | churners | lift | cum_churners_captured |
|---|---|---|---|---|---|
| 1 | 1831 | 0.722 | 1322 | 1.469 | 0.147 |
| 2 | 1831 | 0.657 | 1203 | 1.337 | 0.281 |
| 3 | 1831 | 0.591 | 1083 | 1.204 | 0.401 |
| 4 | 1830 | 0.543 | 993 | 1.104 | 0.512 |
| 5 | 1831 | 0.495 | 907 | 1.008 | 0.612 |
| 6 | 1831 | 0.473 | 866 | 0.963 | 0.709 |
| 7 | 1830 | 0.430 | 787 | 0.875 | 0.796 |
| 8 | 1831 | 0.388 | 711 | 0.790 | 0.875 |
| 9 | 1831 | 0.345 | 631 | 0.701 | 0.945 |
| 10 | 1830 | 0.269 | 492 | 0.547 | 1.000 |

Top 20% of scores captures **28.1%** of churners (precision 0.691). See `figures/gain.png`.

![gain](figures/gain.png)

### Unit economics (ASSUMPTIONS, not measured)
Cost per contact 20, margin per retained customer 300, campaign saves 10% of targeted churners.

| strategy | contacts | churners reached | % of churners | cost | expected profit |
|---|---|---|---|---|---|
| Target top 20% by score | 3661 | 2524 | 28.1 | 73,220.0 | 2,500.0 |
| Target everyone | 18307 | 8995 | 100.0 | 366,140.0 | -96,290.0 |
| Target no one | 0 | 0 | 0.0 | 0.0 | 0.0 |
| Target if score > 0.67 (break-even) | 2711 | 1897 | 21.1 | 54,220.0 | 2,690.0 |

### Drift (PSI, cutoff A vs B; rule of thumb: >0.25 major)
| item | PSI | read |
|---|---|---|
| model score | 0.019 | stable (<0.10) |
| days_since_last | 0.009 | stable (<0.10) |
| order_count | 0.089 | stable (<0.10) |
| aov | 0.010 | stable (<0.10) |
| channel | 0.007 | stable (<0.10) |

Monitoring would track PSI and calibration over time.

### Recommendation
Target the top 20% by score: it catches 28% of churners at 20% of the contact cost, for expected profit of 2,500 under the stated assumptions. Compare with targeting everyone (-96,290) and the break-even rule (2,690). Re-run with your real cost and margin numbers; the winner depends on them.

### Limits
- Synthetic data; no campaign was run, so **no churn reduction can be claimed**. The save rate is an assumption.
- Proving real impact needs a randomised holdout group; size it with a power calculation on the assumed save rate (see section 4).

## 2. Response / cross-sell propensity (randomised campaign)

Synthetic campaigns email a cross-sell offer to a random 50% of eligible customers; the other 50% are a holdout. Outcome = bought the cross-sell item within 14 days. Train on the 2026-06-01 campaign recipients, test on the 2026-09-01 campaign. Features are the same pre-cutoff features as the churn model.

### Campaign result (causal, because assignment was random)
| group | customers | response rate |
|---|---|---|
| Sent offer | 9272 | 0.207 |
| Holdout | 9035 | 0.155 |

Incremental response: **+5.21 pp** (95% CI +4.10 to +6.32).

### Propensity model (recipients of the test campaign)
| model | PR-AUC | ROC-AUC | Precision@20% | Recall@20% |
|---|---|---|---|---|
| Baseline (order count) | 0.269 | 0.600 | 0.290 | 0.281 |
| Logistic regression | 0.285 | 0.617 | 0.300 | 0.291 |
| Gradient boosting | 0.289 | 0.618 | 0.314 | 0.304 |

Best model: **Gradient boosting** (calibration error ECE 0.021).

### Propensity vs incrementality
| propensity quintile (1=highest) | sent rate | holdout rate | incremental (pp) | 95% CI low | 95% CI high |
|---|---|---|---|---|---|
| 1 | 0.314 | 0.234 | 8.012 | 5.137 | 10.887 |
| 2 | 0.239 | 0.187 | 5.188 | 2.537 | 7.840 |
| 3 | 0.197 | 0.141 | 5.602 | 3.183 | 8.021 |
| 4 | 0.166 | 0.111 | 5.550 | 3.323 | 7.778 |
| 5 | 0.116 | 0.099 | 1.744 | -0.260 | 3.748 |

![quintiles](figures/response_quintiles.png)

Propensity ranks who is likely to buy; the holdout shows how much of that the offer caused. Here the offer adds +8.0 pp in the highest-propensity quintile and +1.7 pp (95% CI -0.3 to +3.7) in the lowest, so the offer has no detectable effect on the least likely buyers. In real data propensity and incrementality can diverge much more, which is the case for an uplift model (predicting treated minus untreated outcomes) once a randomised holdout exists.

### Unit economics (ASSUMPTIONS: cost per send 8, margin per purchase 200)
| strategy | customers | naive profit | incremental profit |
|---|---|---|---|
| Offer to top 20% by propensity | 3662 | 172,104 | 29,385 |
| Offer to top 80% (skip lowest quintile) | 14645 | 466,640 | 59,584 |
| Offer to bottom 40% by propensity | 7323 | 122,216 | -4,544 |
| Offer to everyone | 18307 | 515,944 | 44,425 |
| Offer to no one | 0 | 0 | 0 |

"Naive profit" counts every purchase by offered customers; "incremental profit" counts only the lift over the holdout. For the top 20% the naive view overstates profit about 6x. Best strategy on the incremental view: **Offer to top 80% (skip lowest quintile)**.

### Limits
Synthetic data and planted effects: the model recovers the rules I wrote, not real behaviour. Quintile-level incremental estimates have wide confidence intervals; treat them as direction, not precision. The "top 80%" strategy was picked after seeing this test campaign, so it would need confirming on a new one. No real campaign was run.

## 3. Causal impact with difference-in-differences

A free-shipping / loyalty programme launched on 1 Jun 2026 in 12 of 24 synthetic cities. Launch was **not randomised**: launch cities are bigger, with higher baseline orders. Outcome = orders per customer-month (6,000 customers, Oct 2025 to Sep 2026). The true effect is known because I planted it: +0.10 on the log scale, about +10.5% orders.

### Estimates (orders per customer-month; two-way fixed effects, standard errors clustered by city)
| scenario | true effect | naive: treated vs control (post) | naive: treated before/after | DiD estimate | DiD 95% CI | placebo estimate | pre-trend test p |
|---|---|---|---|---|---|---|---|
| A: parallel trends hold | 0.066 | 0.162 | -0.021 | 0.050 | +0.017 to +0.083 | -0.012 | 0.560 |
| B: launch cities already trending up | 0.080 | 0.322 | 0.067 | 0.137 | +0.103 to +0.170 | 0.028 | 0.003 |

![event study](figures/did_event_study.png)

### How to read it
- Comparing launch and non-launch cities after launch is biased, because launch cities were already larger. A before/after of launch cities alone is biased by the common time trend.
- **Scenario A:** the pre-launch event-study points sit near zero (pre-trend test p = 0.56) and the placebo estimate is near zero, so the DiD estimate of +0.050 (95% CI +0.017 to +0.083) covers the true +0.066.
- **Scenario B:** launch cities were already trending up. The pre-launch points slope upward (pre-trend test p = 0.003), and DiD returns +0.137 (95% CI +0.103 to +0.170), which misses the true +0.080. This is the case where DiD should **not** be trusted: the parallel-trends assumption fails and the estimate is confounded.

### When not to use it
Check pre-trends before reading any DiD number. If they diverge, or the placebo fails, don't report the estimate as causal. Options are synthetic control or matching on pre-period behaviour, or a randomised rollout next time. Matching and propensity-score methods only adjust for what is observed, so they cannot fix unobserved differences between launch and non-launch cities.

### Limits
Synthetic data with a planted effect. With 24 cities, clustered standard errors are approximate; real work should use a wild-cluster bootstrap or similar. Orders are modelled linearly in levels here for readability. The data were generated with percentage effects and launch cities have higher baselines, so additive parallel trends holds only approximately; a Poisson model (used in module 4's power simulation) estimates the percentage effect directly and is the better choice for real work.

## 4. Power and sample-size planning

Settings: significance level 0.05, power 80%, two-sided tests, equal-sized arms. Power means the chance of detecting an effect that really exists.

### A. Response campaign: how big must the holdout be?
Baseline purchase rate in the holdout: 15.5% (9,035 customers).

| lift to detect (pp) | customers per arm |
|---|---|
| 1 | 21,041 |
| 2 | 5,390 |
| 3 | 2,452 |
| 5 | 921 |

| customers per arm | min detectable lift (pp) |
|---|---|
| 500 | 6.9 |
| 1,000 | 4.8 |
| 2,000 | 3.3 |
| 4,500 | 2.2 |
| 9,035 | 1.5 |

| test | true lift (pp) | power |
|---|---|---|
| one propensity quintile (1,807 per arm) | 2 | 0.485 |
| one propensity quintile (1,807 per arm) | 5 | 0.995 |
| whole campaign (9,035 per arm) | 5 | 1.000 |

The whole campaign had ample power for a lift near 5 pp, but one quintile has less data, which is why the lowest-quintile result earlier was inconclusive. Plan holdouts for the smallest segment you intend to read, not just the total.

### B. Churn-retention campaign: holdout needed to prove the assumed save rate
Among the targeted top 20%, 69% churn. A campaign that saves a share of those churners lowers that rate (assumptions, not measurements).

| assumed save rate | churn in targeted group | churn falls by (pp) | customers per arm | total to contact/hold |
|---|---|---|---|---|
| 5% | 69% | 3.5 | 2,896 | 5,792 |
| 10% | 69% | 6.9 | 742 | 1,484 |
| 15% | 69% | 10.4 | 336 | 672 |

The test cutoff has about 3,661 customers in the top 20%, which is enough for a 10% save rate if all of them were split into two arms. A small assumed effect needs a large test, so decide up front whether the expected profit justifies running it.

### C. Difference-in-differences: power by simulation (60 simulated panels per cell)
Share of simulations with p < 0.05 (Poisson regression on city-month order counts with city and month fixed effects, standard errors clustered by city; the effect is on the log scale, so it matches how the data were generated). Row 0.00 is the false-positive rate and should be near 0.05.

| true effect (log) | 12 cities | 24 cities | 48 cities |
|---|---|---|---|
| 0.00 | 0.07 | 0.02 | 0.02 |
| 0.05 | 0.30 | 0.52 | 0.80 |
| 0.10 | 0.78 | 0.97 | 1.00 |

Power rises with the number of cities, because cities are the unit of clustering: a small effect (0.05) is missed most of the time with 12 cities. Check the false-positive row too, since few clusters make standard errors unreliable in either direction.

### Limits
Normal-approximation formulas assume independent customers and a fixed baseline rate. Real campaigns have drift and repeated contacts. A linear model on order levels would be biased here because launch cities have higher baselines (a common percentage trend is a bigger absolute change in bigger cities), which is why this simulation uses a Poisson model. Simulation counts are small (60 per cell), so read the DiD grid as rough, with noise of a few points.

## Overall limits
- Synthetic data; no real campaign or launch was run, so no real churn reduction or revenue impact can be claimed.
- Economics use stated assumptions (costs, margins, save rates), not measured values.
- Real use would add monitoring of PSI and calibration over time, and a randomised holdout to prove impact.
