"""A model for a student who enters their own section's results only."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "3")
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
import warnings
warnings.filterwarnings("ignore")
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor
from common import *
import refit

pd.set_option("display.width", 220)
t = pd.read_pickle(CACHE / "table_extra.pkl")
base = baseline()
spec = model.PRODUCTION
final = pd.read_pickle(CACHE / "final_oos.pkl")
q = pd.read_pickle(CACHE / "final_quantiles.pkl")


def both(frame, name):
    return 0.5 * ((frame[f"q_{name}_0.9"] - frame[f"q_{name}_0.1"]) / 2.563).clip(lower=0.03) + 0.5 * ((frame[f"q_{name}_0.975"] - frame[f"q_{name}_0.025"]) / 3.92).clip(lower=0.03)


real = base.copy()
for column in final.columns:
    real[column] = final[column]
for name in ("min", "median"):
    real[f"sig_{name}"] = both(q, name).reindex(real.index).fillna(real[f"sig_{name}"])

PREV = ["prev_log_median", "prev_gap"]
PEERS = ["course_prev_log_median", "course_prev_log_min", "twin_prev_log_median"]
COLD = ["h_other_log_median", "h_dept_log_median"]
GBM = {"learning_rate": 0.03, "max_iter": 400, "max_depth": 5, "min_samples_leaf": 40}
ALL_LATER = features.LATER_NUMERIC + list(spec.add) + PREV + PEERS + COLD
COURSE_LEVEL = ["prof_hot_gap", "log_course_hot", "course_r1_left_share", "course_prev_unfilled", "course_prev_top"] + PEERS
SECTION = [c for c in ALL_LATER if c not in COURSE_LEVEL]
OPTIONS = {"blend": 0.7, "gbm": GBM}
QUANTILE = dict(max_depth=4, learning_rate=0.05, max_iter=250, min_samples_leaf=40, l2_regularization=1.0, random_state=0)


def term_job(term):
    history = t[(t["tidx"] < term) & (t["window_rank"] > 11)]
    train = history[history["had_bids"].astype(bool)]
    rows = t[(t["tidx"] == term) & (t["window_rank"] > 11)]
    fitted = refit.fit_family(history, SECTION, OPTIONS)
    out = refit.predict_family(fitted, rows, OPTIONS)
    prep = model.fit_prep(train, SECTION)
    for name in ("min", "median"):
        for level in (0.025, 0.1, 0.9, 0.975):
            model_q = HistGradientBoostingRegressor(loss="quantile", quantile=level, **QUANTILE).fit(model.design(prep, train), train[f"log_{name}"].to_numpy())
            out[f"q_{name}_{level}"] = model_q.predict(model.design(prep, rows))
    return out


extra = pd.concat(Parallel(n_jobs=4)(delayed(term_job)(term) for term in range(2, 8)))
extra.to_pickle(CACHE / "section.pkl")
frame = real.copy()
for name in ("min", "median"):
    frame.loc[extra.index, f"mu_{name}"] = extra[f"mu_{name}"]
    frame.loc[extra.index, f"sig_{name}"] = both(extra, name)
later = lambda r: r["bucket"] != "R1W1"
contested = lambda r: r["contested"] & (r["bucket"] != "R1W1")
scores = score(frame)
ref = score(real)
print("Everything entered (full model)"); print(summary(ref, later).round(3).to_string(index=False))
print("Own section only (dedicated model)"); print(summary(scores, later).round(3).to_string(index=False))
print("likely to fill up"); print(summary(ref, contested).round(3).to_string(index=False)); print(summary(scores, contested).round(3).to_string(index=False))
later_only = lambda s: {k: v[v["bucket"] != "R1W1"] for k, v in s.items()}
show("own section model vs full model", later_only(ref), later_only(scores))
