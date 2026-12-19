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
