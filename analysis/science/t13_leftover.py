"""Do a prof's leftover-seat record and last Round 1 price improve min and median?

Same rule as the other trials: at least 3 of the 4 terms better, and a Holm
correction across every test here. Development terms only. The later and blind
families are tested separately, because this term's results hide the gap in one
and not the other.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
import warnings
warnings.filterwarnings("ignore")
from joblib import Parallel, delayed
from common import *

t = features.build_features(io.load_dev())
assert t["tidx"].max() == 7
LEFT = ("h_left_fill", "h_left_log_clearing")
ANCHOR = ("log_anchor_median", "log_anchor_min", "anchor_x_seats")
BASE = ("h_prof_log_clearing",)
base = model.replace(model.PRODUCTION, add=BASE, blind_add=())
SPECS = {
    "current": base,
    "leftover record": model.replace(base, add=BASE + LEFT),
    "last Round 1 price": model.replace(base, add=BASE + ANCHOR),
    "both": model.replace(base, add=BASE + LEFT + ANCHOR),
}


def job(name, kind):
    spec = SPECS[name]
    oos = model.walk_forward(t, spec) if kind == "later" else model.walk_forward_blind(t, spec)
    return name, kind, score(oos, spec), oos[["tidx", "window_rank", "filled", "fill_raw", "bucket"]]


results = Parallel(n_jobs=8)(delayed(job)(name, kind) for name in SPECS for kind in ("later", "blind"))
scores = {(name, kind): value for name, kind, value, _ in results}
pd.to_pickle(results, CACHE / "leftover.pkl")
tests = []
for kind in ("later", "blind"):
    for name in SPECS:
        if name == "current":
            continue
        for price, entry in compare(scores[("current", kind)], scores[(name, kind)], draws=20000, seed=1).items():
            tests.append((kind, name, price, entry["gain_pct"], entry["p"], entry["terms_better"]))
tests.sort(key=lambda item: item[4])
count = len(tests)
alive = True
print(f"{count} tests; Holm thresholds run from {0.05 / count:.4f} up to 0.05")
for order, (kind, name, price, gain, p, terms) in enumerate(tests):
    threshold = 0.05 / (count - order)
    alive = alive and p <= threshold
    print(f"{kind:6s} {name:20s} {price:7s} gain {gain:+.2f}%  p={p:.5f}  needs<={threshold:.4f}  terms {terms}/4  {'PASS' if alive and terms >= 3 else 'fail'}")
