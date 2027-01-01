"""Value of real same-term results, and which inputs the tree spread needs."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
import warnings
warnings.filterwarnings("ignore")
from joblib import Parallel, delayed
from common import *
import refit

t = pd.read_pickle(CACHE / "table_extra.pkl")
base = baseline()
SAME_TERM = ["log_r1_median", "log_r1_min", "r1_left_share", "has_r1", "prof_hot_gap", "log_course_hot", "course_r1_left_share",
             "prev_had_seats", "prev_filled", "prev_log_clearing", "prev_log_min", "course_prev_unfilled", "course_prev_top"]

# Stand-ins: last same-type term's value for the same course and section number,
# which is what the app shows when nothing has been entered.
def stand_in(frame):
    frame = frame.copy()
    lookup = frame[list(dict.fromkeys(["tidx", "course", "section", "window_rank"] + SAME_TERM))].copy()
    lookup["tidx"] = lookup["tidx"] + 2
    merged = frame[["tidx", "course", "section", "window_rank"]].merge(lookup, on=["tidx", "course", "section", "window_rank"], how="left")
    merged.index = frame.index
    for column in SAME_TERM:
        frame[column] = merged[column]
    return frame


def walk_stand_in():
    """Train on real inputs, as production does, then predict with last year's."""
    output = refit.walk(t, base, {})
    swapped = stand_in(t)
    pieces = []
    spec = model.PRODUCTION
    for term in range(2, 8):
        history = t[t["tidx"] < term]
        rows = swapped[(swapped["tidx"] == term) & (swapped["window_rank"] > 11)]
        train = history[history["window_rank"] > 11]
        columns = features.LATER_NUMERIC + list(spec.add)
        fitted = refit.fit_family(train, columns, {})
        pieces.append(refit.predict_family(fitted, rows, {}))
    new = pd.concat(pieces)
    output.loc[new.index, "mu_median"] = new["mu_median"]
    output.loc[new.index, "mu_min"] = new["mu_min"]
    return output


def later_only(scores):
    return {name: rows[rows["bucket"] != "R1W1"] for name, rows in scores.items()}


pd.set_option("display.width", 220)
ref = pd.read_pickle(CACHE / "trial_replica of production.pkl")["scores"]
stale = score(walk_stand_in())
print("Real results from this term against last year's stand-ins (windows after R1W1)")
print(summary(later_only(ref)).round(3).to_string(index=False))
print(summary(later_only(stale)).round(3).to_string(index=False))
show("stand-ins vs real", later_only(ref), later_only(stale))
for b in ["R1A W1", "R1A W3", "R1B", "R2"]:
    pick = lambda r: r["bucket"] == b
    print(b); print(pd.concat([summary(ref, pick), summary(stale, pick)])[["price", "CRPS", "MAE", "typical", "within10"]].round(3).to_string(index=False))
