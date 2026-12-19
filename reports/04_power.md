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
