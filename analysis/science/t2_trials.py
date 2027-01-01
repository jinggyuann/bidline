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
plain = table()
assert (t[["tidx", "window_rank", "course", "section"]].values == plain[["tidx", "window_rank", "course", "section"]].values).all()
base = baseline()


def swap(frame, strength):
    frame = frame.copy()
    for name in ("log_median", "log_min", "log_clearing"):
        frame[f"h_{name}"] = frame[f"pp{strength}_{name}"]
    return frame


TRIALS = {
    "replica of production": {},
    "Tobit censoring at e$10": {"censored": True},
    "Min fitted directly": {"direct_min": True},
    "Prev window: section median": {"add": ["prev_log_median", "prev_gap"]},
    "Prev window: course and twin peers": {"add": ["course_prev_log_median", "course_prev_log_min", "twin_prev_log_median"]},
    "Partial pooling k=2": {"table": 2},
    "Partial pooling k=5": {"table": 5},
    "Cold start: other term and dept": {"add": ["h_other_log_median", "h_dept_log_median"], "add_r1": ["h_other_log_median", "h_dept_log_median"]},
    "Smoothing: recent trend": {"add": ["h_trend"], "add_r1": ["h_trend"]},
    "Supply shock": {"add": ["supply_shock", "seat_ratio"], "add_r1": ["supply_shock", "seat_ratio"]},
    "Term state so far": {"add": ["term_state"]},
    "Market mood last same term": {"add": ["mood_last_same_type"], "add_r1": ["mood_last_same_type"]},
    "Prof history in R1W1": {"add_r1": ["h_prof_log_clearing"]},
    "Robust loss (L1)": {"gbm": {"loss": "absolute_error"}},
    "Monotone in seats and history": {"monotone": {"log_seats": -1, "h_log_median": 1, "log_r1_median": 1, "prev_log_min": 1}},
    "Bagging 5 boosters": {"bags": 5},
    "Slower deeper boosting": {"gbm": {"learning_rate": 0.03, "max_iter": 400, "max_depth": 5, "min_samples_leaf": 40}},
    "Shallower boosting": {"gbm": {"max_depth": 3, "max_iter": 300, "min_samples_leaf": 50}},
    "Blend 30% trees": {"blend": 0.3},
    "Blend 70% trees": {"blend": 0.7},
}


def run(name, options):
    started = time.time()
    options = dict(options)
    data = swap(t, options.pop("table")) if "table" in options else t
    oos = refit.walk(data, base, options)
    scores = score(oos)
    pd.to_pickle({"oos": oos[["mu_median", "mu_min", "sig_median", "sig_min"]], "scores": scores}, CACHE / f"trial_{name}.pkl")
    return name, time.time() - started


names = sys.argv[1:] or list(TRIALS)
for name, seconds in Parallel(n_jobs=5)(delayed(run)(name, TRIALS[name]) for name in names):
    print(f"done {name} {seconds:.0f}s", flush=True)
