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
