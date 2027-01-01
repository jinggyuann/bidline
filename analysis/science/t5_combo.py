import os
os.environ.setdefault("OMP_NUM_THREADS", "3")
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
import warnings
warnings.filterwarnings("ignore")
from joblib import Parallel, delayed
from common import *
import refit

t = pd.read_pickle(CACHE / "table_extra.pkl")
base = baseline()
PREV = ["prev_log_median", "prev_gap"]
PEERS = ["course_prev_log_median", "course_prev_log_min", "twin_prev_log_median"]
COLD = ["h_other_log_median", "h_dept_log_median"]
SUPPLY = ["supply_shock", "seat_ratio"]
SLOW = {"learning_rate": 0.03, "max_iter": 400, "max_depth": 5, "min_samples_leaf": 40}


def combo(prev=True, peers=True, cold=True, supply=True, tobit=True, direct=True, slow=True, blend=0.5):
    options = {"add": [], "add_r1": [], "blend": blend}
    if prev:
        options["add"] += PREV
    if peers:
        options["add"] += PEERS
    if cold:
        options["add"] += COLD
        options["add_r1"] += COLD
    if supply:
        options["add"] += SUPPLY
        options["add_r1"] += SUPPLY
    options["censored"] = tobit
    options["direct_min"] = direct
    if slow:
        options["gbm"] = SLOW
    return options


TRIALS = {
    "all": combo(),
    "all, blend 70": combo(blend=0.7),
    "without direct min": combo(direct=False),
    "without Tobit": combo(tobit=False),
    "without slower trees": combo(slow=False),
    "without previous window": combo(prev=False),
    "without peers": combo(peers=False),
    "without cold start": combo(cold=False),
    "without supply": combo(supply=False),
}


def run(name, options):
    oos = refit.walk(t, base, options)
    scores = score(oos)
    pd.to_pickle({"oos": oos[["mu_median", "mu_min", "sig_median", "sig_min"]], "scores": scores}, CACHE / f"combo_{name}.pkl")
    return name


for name in Parallel(n_jobs=5)(delayed(run)(name, options) for name, options in TRIALS.items()):
    print("done", name, flush=True)
ref = pd.read_pickle(CACHE / "trial_replica of production.pkl")["scores"]
pd.set_option("display.width", 220)
everything = pd.read_pickle(CACHE / "combo_all.pkl")["scores"]
print(summary(ref).round(3).to_string(index=False))
print(summary(everything).round(3).to_string(index=False))
for name in TRIALS:
    show(name + " vs production", ref, pd.read_pickle(CACHE / f"combo_{name}.pkl")["scores"])
print("--- each part against the full combination (positive = the part is worth keeping)")
for name in TRIALS:
    if name != "all":
        show(name, pd.read_pickle(CACHE / f"combo_{name}.pkl")["scores"], everything)
