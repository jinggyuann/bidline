"""What happens when this term's earlier results are not available to the model."""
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
for name in ("min", "median"):
    both = 0.5 * ((q[f"q_{name}_0.9"] - q[f"q_{name}_0.1"]) / 2.563).clip(lower=0.03) + 0.5 * ((q[f"q_{name}_0.975"] - q[f"q_{name}_0.025"]) / 3.92).clip(lower=0.03)
    real[f"sig_{name}"] = both.reindex(real.index).fillna(real[f"sig_{name}"])

PREV = ["prev_log_median", "prev_gap"]
PEERS = ["course_prev_log_median", "course_prev_log_min", "twin_prev_log_median"]
COLD = ["h_other_log_median", "h_dept_log_median"]
GBM = {"learning_rate": 0.03, "max_iter": 400, "max_depth": 5, "min_samples_leaf": 40}
ALL_LATER = features.LATER_NUMERIC + list(spec.add) + PREV + PEERS + COLD
SAME_TERM = ["log_r1_median", "log_r1_min", "r1_left_share", "has_r1", "prof_hot_gap", "log_course_hot", "course_r1_left_share",
             "prev_had_seats", "prev_filled", "prev_log_clearing", "prev_log_min", "course_prev_unfilled", "course_prev_top"] + PREV + PEERS
BLIND = [c for c in ALL_LATER if c not in SAME_TERM]
OPTIONS = {"blend": 0.7, "gbm": GBM}


def stand_in(frame):
    frame = frame.copy()
    lookup = frame[["tidx", "course", "section", "window_rank"] + SAME_TERM].copy()
    lookup["tidx"] = lookup["tidx"] + 2
    merged = frame[["tidx", "course", "section", "window_rank"]].merge(lookup, on=["tidx", "course", "section", "window_rank"], how="left")
    merged.index = frame.index
    for column in SAME_TERM:
        frame[column] = merged[column]
    return frame


swapped = stand_in(t)


def term_job(term):
    """One term: mean and quantile models, with full and blind inputs."""
    history = t[(t["tidx"] < term) & (t["window_rank"] > 11)]
    train = history[history["had_bids"].astype(bool)]
    stale_rows = swapped[(swapped["tidx"] == term) & (swapped["window_rank"] > 11)]
    rows = t[(t["tidx"] == term) & (t["window_rank"] > 11)]
    out = pd.DataFrame(index=rows.index)
    fitted = refit.fit_family(history, ALL_LATER, OPTIONS)
    stale = refit.predict_family(fitted, stale_rows, OPTIONS)
    out["stale_mu_median"], out["stale_mu_min"] = stale["mu_median"], stale["mu_min"]
    blind_fit = refit.fit_family(history, BLIND, OPTIONS)
    blind = refit.predict_family(blind_fit, rows, OPTIONS)
    out["blind_mu_median"], out["blind_mu_min"] = blind["mu_median"], blind["mu_min"]
    prep_full = model.fit_prep(train, ALL_LATER)
    prep_blind = model.fit_prep(train, BLIND)
    for name in ("min", "median"):
        for level in (0.025, 0.1, 0.9, 0.975):
            settings = dict(loss="quantile", quantile=level, max_depth=4, learning_rate=0.05, max_iter=250, min_samples_leaf=40, l2_regularization=1.0, random_state=0)
            target = train[f"log_{name}"].to_numpy()
            full = HistGradientBoostingRegressor(**settings).fit(model.design(prep_full, train), target)
            out[f"stale_q_{name}_{level}"] = full.predict(model.design(prep_full, stale_rows))
            only = HistGradientBoostingRegressor(**settings).fit(model.design(prep_blind, train), target)
            out[f"blind_q_{name}_{level}"] = only.predict(model.design(prep_blind, rows))
    return out


parts = Parallel(n_jobs=4)(delayed(term_job)(term) for term in range(2, 8))
extra = pd.concat(parts)
extra.to_pickle(CACHE / "blind.pkl")


def variant(prefix):
    frame = real.copy()
    for name in ("min", "median"):
        frame.loc[extra.index, f"mu_{name}"] = extra[f"{prefix}_mu_{name}"]
        both = 0.5 * ((extra[f"{prefix}_q_{name}_0.9"] - extra[f"{prefix}_q_{name}_0.1"]) / 2.563).clip(lower=0.03) + 0.5 * ((extra[f"{prefix}_q_{name}_0.975"] - extra[f"{prefix}_q_{name}_0.025"]) / 3.92).clip(lower=0.03)
        frame.loc[extra.index, f"sig_{name}"] = both
    return frame


def later(scores):
    return {name: rows[rows["bucket"] != "R1W1"] for name, rows in scores.items()}


stale_frame = variant("stale")
blind_frame = variant("blind")
print("A. full inputs, real results"); print(summary(later(score(real))).round(3).to_string(index=False))

# B. What the app does today: stand-ins scored against calibration learned on real inputs.
output = {"min": [], "median": []}
for term in EVAL_TERMS:
    mixed = pd.concat([real[real["tidx"] < term], stale_frame[stale_frame["tidx"] == term]])
    rows = model.score_term(mixed, term, spec)
    for name in output:
        output[name].append(row_scores(rows, name, spec))
app_today = {name: pd.concat(parts) for name, parts in output.items()}
print("B. stand-ins, calibration from real inputs (the app today)"); print(summary(later(app_today)).round(3).to_string(index=False))
print("C. stand-ins, own calibration"); print(summary(later(score(stale_frame))).round(3).to_string(index=False))
blind_scores = score(blind_frame)
print("D. separate model with no same-term inputs, own calibration"); print(summary(later(blind_scores)).round(3).to_string(index=False))
show("D against C", later(score(stale_frame)), later(blind_scores))
for label, picker in (("likely to fill up", lambda r: r["contested"] & (r["bucket"] != "R1W1")),):
    print(label)
    print("B"); print(summary(app_today, picker).round(3).to_string(index=False))
    print("D"); print(summary(blind_scores, picker).round(3).to_string(index=False))
