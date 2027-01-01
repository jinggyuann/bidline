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
PREV = ["prev_log_median", "prev_gap"]
PEERS = ["course_prev_log_median", "course_prev_log_min", "twin_prev_log_median"]
COLD = ["h_other_log_median", "h_dept_log_median"]
OPTIONS = {
    "add": PREV + PEERS + COLD,
    "add_r1": COLD,
    "blend": 0.7,
    "gbm": {"learning_rate": 0.03, "max_iter": 400, "max_depth": 5, "min_samples_leaf": 40},
}
oos = refit.walk(t, base, OPTIONS)
oos[["mu_median", "mu_min", "sig_median", "sig_min"]].to_pickle(CACHE / "final_oos.pkl")
ref = score(base)
final = score(oos)
print(summary(ref).round(3).to_string(index=False))
print(summary(final).round(3).to_string(index=False), flush=True)
show("finalist centre vs production", ref, final)

LEVELS_Q = (0.025, 0.1, 0.9, 0.975)


def one(term, family, name, level):
    history = t[(t["tidx"] < term) & t["had_bids"].astype(bool)]
    rows = t[t["tidx"] == term]
    if family == "r1":
        train = history[(history["window_rank"] == 11) & (history["tidx"] >= 1)]
        chosen = rows[rows["window_rank"] == 11]
        columns = features.R1_NUMERIC + COLD
    else:
        train = history[history["window_rank"] > 11]
        chosen = rows[rows["window_rank"] > 11]
        columns = features.LATER_NUMERIC + list(spec.add) + PREV + PEERS + COLD
    if chosen.empty:
        return None
    prep = model.fit_prep(train, columns)
    fitted = HistGradientBoostingRegressor(
        loss="quantile", quantile=level, max_depth=4, learning_rate=0.05, max_iter=250, min_samples_leaf=40, l2_regularization=1.0, random_state=0
    ).fit(model.design(prep, train), train[f"log_{name}"].to_numpy())
    return name, level, pd.Series(fitted.predict(model.design(prep, chosen)), index=chosen.index)


jobs = [(term, family, name, level) for term in range(2, 8) for family in ("r1", "later") for name in ("min", "median") for level in LEVELS_Q]
frame = pd.DataFrame(index=t.index)
for item in Parallel(n_jobs=4)(delayed(one)(*job) for job in jobs):
    if item is None:
        continue
    name, level, values = item
    column = f"q_{name}_{level}"
    if column not in frame:
        frame[column] = np.nan
    frame.loc[values.index, column] = values
frame.to_pickle(CACHE / "final_quantiles.pkl")


def band(name, low, high, scale):
    return ((frame[f"q_{name}_{high}"] - frame[f"q_{name}_{low}"]) / scale).clip(lower=0.03)


def report(label, other):
    show(label, ref, other)
    print(summary(other).round(3).to_string(index=False))
    for name in other:
        a, b = ref[name], other[name].reindex(ref[name].index)
        for coverage in (80, 95):
            print(f"   {name} {coverage}: interval score {winkler(a, coverage).mean():.2f} -> {winkler(b, coverage).mean():.2f}; median width {a[f'width{coverage}'].median():.1f} -> {b[f'width{coverage}'].median():.1f}")
    sys.stdout.flush()


candidate = oos.copy()
for name in ("min", "median"):
    candidate[f"sig_{name}"] = band(name, 0.1, 0.9, 2.563).reindex(candidate.index).fillna(candidate[f"sig_{name}"])
report("finalist + 10-90 width", score(candidate))

candidate = oos.copy()
for name in ("min", "median"):
    both = 0.5 * band(name, 0.1, 0.9, 2.563) + 0.5 * band(name, 0.025, 0.975, 3.92)
    candidate[f"sig_{name}"] = both.reindex(candidate.index).fillna(candidate[f"sig_{name}"])
report("finalist + both-band width", score(candidate))
scores = score(candidate)

# Point estimate at the calibrated middle (Gneiting 2011).
output = {"min": [], "median": []}
for term in EVAL_TERMS:
    rows = model.score_term(candidate, term, spec)
    calibration = rows.attrs["calibration"]
    for name in output:
        shift = model._by_group(rows, calibration, name, lambda grid, positions: np.full(len(positions), np.interp(0.5, model.LEVELS, grid)))
        rows["point_shift_" + name] = shift * rows[f"sig_{name}"].to_numpy()
        output[name].append(row_scores(rows, name, spec))
shifted = {name: pd.concat(parts) for name, parts in output.items()}
print("point estimates: production, finalist, finalist at calibrated middle")
print(pd.concat([summary(ref), summary(scores), summary(shifted)])[["price", "MAE", "typical", "within10"]].round(3).to_string(index=False))
print({k: (round(v["gain_pct"], 2), v["ci"], v["terms_better"]) for k, v in compare(scores, shifted, "abs_error", draws=5000).items()})
for label, picker in (("likely to fill up", lambda r: r["contested"]), ("popular", lambda r: r["popular"]), ("R1W1", lambda r: r["bucket"] == "R1W1"), ("R1A W1", lambda r: r["bucket"] == "R1A W1")):
    print(label)
    print(pd.concat([summary(ref, picker), summary(shifted, picker)]).round(3).to_string(index=False))
