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
