"""Settings shared by the experiment scripts.

`QUICK=1` in the environment switches every script to a small smoke test on synthetic data.
"""
import os

QUICK = os.environ.get("QUICK", "0") == "1"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")          # written by the experiment scripts
os.makedirs(RESULTS, exist_ok=True)

# kind of bounds on the group proportions (see figmeans.data.group_bounds): "abs" = rho_g +- EPS for two groups,
# "rel" = [rho_g (1 - DELTA), rho_g / (1 - DELTA)] for Bank, whose protected attribute has three groups
BOUND = {"Bank": "rel", "Census": "abs", "Creditcard": "abs", "Diabetes": "abs", "Census1990": "abs"}
EPS, DELTA = 0.05, 0.2

ALPHA_DIRICHLET = 0.5        # concentration of the Dirichlet split of every group over the clients
MAX_ITER = 20                # maximum number of rounds of every algorithm
