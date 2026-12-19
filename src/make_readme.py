"""Stitch reports/*.md into README.md."""
import os, glob
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEADER = """# Retail Customer Analytics: Churn, Response Targeting and Causal Impact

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

"""
FOOTER = """
## Overall limits
- Synthetic data; no real campaign or launch was run, so no real churn reduction or revenue impact can be claimed.
- Economics use stated assumptions (costs, margins, save rates), not measured values.
- Real use would add monitoring of PSI and calibration over time, and a randomised holdout to prove impact.
"""
parts = [open(f).read().rstrip() + "\n" for f in sorted(glob.glob(os.path.join(ROOT, "reports", "*.md")))]
open(os.path.join(ROOT, "README.md"), "w").write(HEADER + "\n".join(parts) + FOOTER)
print("README.md written from", len(parts), "sections")
