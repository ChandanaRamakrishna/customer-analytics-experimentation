import os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
for script in ["churn.py", "response_propensity.py", "causal_did.py", "power_analysis.py", "make_readme.py"]:
    print(f"\n=== {script} ===")
    subprocess.run([sys.executable, os.path.join(here, script)], check=True)
