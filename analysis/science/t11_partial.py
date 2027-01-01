"""Two build decisions: partial entry by a student, and smaller quantile models."""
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
real = base.copy()
for column in final.columns:
    real[column] = final[column]


def both(frame_q, name):
    return 0.5 * ((frame_q[f"q_{name}_0.9"] - frame_q[f"q_{name}_0.1"]) / 2.563).clip(lower=0.03) + 0.5 * ((frame_q[f"q_{name}_0.975"] - frame_q[f"q_{name}_0.025"]) / 3.92).clip(lower=0.03)


for name in ("min", "median"):
    real[f"sig_{name}"] = both(q, name).reindex(real.index).fillna(real[f"sig_{name}"])
ref = score(real)
print(summary(ref).round(3).to_string(index=False), flush=True)

PREV = ["prev_log_median", "prev_gap"]
PEERS = ["course_prev_log_median", "course_prev_log_min", "twin_prev_log_median"]
COLD = ["h_other_log_median", "h_dept_log_median"]
GBM = {"learning_rate": 0.03, "max_iter": 400, "max_depth": 5, "min_samples_leaf": 40}
ALL_LATER = features.LATER_NUMERIC + list(spec.add) + PREV + PEERS + COLD
OPTIONS = {"blend": 0.7, "gbm": GBM}
# A student can read their own section in BOSS; whole-course figures stay as last year's.
COURSE_LEVEL = ["prof_hot_gap", "log_course_hot", "course_r1_left_share", "course_prev_unfilled", "course_prev_top"] + PEERS


def stale_columns(frame, columns):
    frame = frame.copy()
    lookup = frame[["tidx", "course", "section", "window_rank"] + columns].copy()
    lookup["tidx"] = lookup["tidx"] + 2
    merged = frame[["tidx", "course", "section", "window_rank"]].merge(lookup, on=["tidx", "course", "section", "window_rank"], how="left")
    merged.index = frame.index
    for column in columns:
        frame[column] = merged[column]
    return frame


partial = stale_columns(t, COURSE_LEVEL)


def partial_job(term):
    fitted = refit.fit_family(t[(t["tidx"] < term) & (t["window_rank"] > 11)], ALL_LATER, OPTIONS)
    rows = partial[(partial["tidx"] == term) & (partial["window_rank"] > 11)]
    return refit.predict_family(fitted, rows, OPTIONS)


pieces = pd.concat(Parallel(n_jobs=4)(delayed(partial_job)(term) for term in EVAL_TERMS))
output = {"min": [], "median": []}
for term in EVAL_TERMS:
    mixed = pd.concat([real[real["tidx"] < term], real[real["tidx"] == term]]).copy()
    chosen = pieces.index[pieces.index.isin(mixed.index[mixed["tidx"] == term])]
    mixed.loc[chosen, "mu_median"] = pieces.loc[chosen, "mu_median"]
    mixed.loc[chosen, "mu_min"] = pieces.loc[chosen, "mu_min"]
    rows = model.score_term(mixed, term, spec)
    for name in output:
        output[name].append(row_scores(rows, name, spec))
scores = {name: pd.concat(parts) for name, parts in output.items()}
later = lambda r: r["bucket"] != "R1W1"
print("Own section real, course-wide figures last year's (full model)")
print(summary(ref, later).round(3).to_string(index=False))
print(summary(scores, later).round(3).to_string(index=False))
contested = lambda r: r["contested"] & (r["bucket"] != "R1W1")
print(summary(scores, contested).round(3).to_string(index=False), flush=True)

# Smaller quantile models for the browser.
SIZES = {"depth 3, 120 trees": dict(max_depth=3, max_iter=120, min_samples_leaf=60, learning_rate=0.08), "depth 3, 200 trees": dict(max_depth=3, max_iter=200, min_samples_leaf=60, learning_rate=0.05)}


def one(term, family, name, level, settings):
    history = t[(t["tidx"] < term) & t["had_bids"].astype(bool)]
    rows = t[t["tidx"] == term]
    if family == "r1":
        train = history[(history["window_rank"] == 11) & (history["tidx"] >= 1)]
        chosen = rows[rows["window_rank"] == 11]
        columns = features.R1_NUMERIC + COLD
    else:
        train = history[history["window_rank"] > 11]
        chosen = rows[rows["window_rank"] > 11]
        columns = ALL_LATER
    if chosen.empty:
        return None
    prep = model.fit_prep(train, columns)
    fitted = HistGradientBoostingRegressor(loss="quantile", quantile=level, l2_regularization=1.0, random_state=0, **settings).fit(model.design(prep, train), train[f"log_{name}"].to_numpy())
    nodes = sum(len(stage[0].nodes) for stage in fitted._predictors)
    return name, level, pd.Series(fitted.predict(model.design(prep, chosen)), index=chosen.index), nodes


for label, settings in SIZES.items():
    jobs = [(term, family, name, level, settings) for term in range(2, 8) for family in ("r1", "later") for name in ("min", "median") for level in (0.025, 0.1, 0.9, 0.975)]
    frame = pd.DataFrame(index=t.index)
    nodes = []
    for item in Parallel(n_jobs=5)(delayed(one)(*job) for job in jobs):
        if item is None:
            continue
        name, level, values, count = item
        nodes.append(count)
        column = f"q_{name}_{level}"
        if column not in frame:
            frame[column] = np.nan
        frame.loc[values.index, column] = values
    candidate = real.copy()
    for name in ("min", "median"):
        candidate[f"sig_{name}"] = both(frame, name).reindex(candidate.index).fillna(candidate[f"sig_{name}"])
    other = score(candidate)
    show(f"quantile {label} vs full size", ref, other)
    print(f"   average nodes per model {np.mean(nodes):.0f}")
    print(summary(other).round(3).to_string(index=False), flush=True)
