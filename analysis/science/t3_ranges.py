"""Post-processing trials: point estimate, spread, conformal calibration."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "3")
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
import warnings
warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingRegressor
from common import *

pd.set_option("display.width", 220)
t = pd.read_pickle(CACHE / "table_extra.pkl")
base = baseline()
extra_columns = [c for c in t.columns if c not in base.columns]
base = base.join(t[extra_columns])
spec = model.PRODUCTION
ref = score(base)
print(summary(ref).round(3).to_string(index=False), flush=True)
groups = [c for c in t.columns if c.startswith("group_")]


def fit_sigma(rows, level, residual, columns, alpha=10.0, kind="ridge"):
    raw = np.column_stack([rows[columns].to_numpy(float), level, rows["popular"].to_numpy(float)])
    medians = np.nanmedian(raw, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    filled = np.where(np.isnan(raw), medians, raw)
    mean, std = filled.mean(axis=0), filled.std(axis=0) + 1e-9
    target = np.log(residual**2 + 1e-3)
    if kind == "ridge":
        weights = model._ridge((filled - mean) / std, target, alpha)
        low_limit, high_limit = np.quantile(model._linear(weights, (filled - mean) / std), [0.005, 0.995])

        def predict(f, l):
            values = np.column_stack([f[columns].to_numpy(float), l, f["popular"].to_numpy(float)])
            values = np.where(np.isnan(values), medians, values)
            return np.exp(0.5 * np.clip(model._linear(weights, (values - mean) / std), low_limit, high_limit))

        return predict
    raw = np.where(np.isnan(raw), medians, raw)
    fitted = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=120, min_samples_leaf=100, l2_regularization=5.0).fit(raw, target)

    def predict_trees(f, l):
        values = np.column_stack([f[columns].to_numpy(float), l, f["popular"].to_numpy(float)])
        return np.exp(0.5 * fitted.predict(np.where(np.isnan(values), medians, values)))

    return predict_trees


def with_sigma(columns, kind="ridge", terms=EVAL_TERMS):
    """Learn spread from errors made on unseen rows, then calibrate as production does."""
    output = {"min": [], "median": []}
    for term in terms:
        frame = base[base["tidx"] <= term].copy()
        past = frame["tidx"] < term
        for name in ("min", "median"):
            target = f"log_{name}"
            bids = frame[past & frame["had_bids"].astype(bool)]
            for family, mask_fn in (("r1", lambda f: f["window_rank"] == 11), ("later", lambda f: f["window_rank"] > 11)):
                train = bids[mask_fn(bids)]
                predictor = fit_sigma(train, train[f"mu_{name}"].to_numpy(), (train[target] - train[f"mu_{name}"]).to_numpy(), columns, kind=kind)
                chosen = mask_fn(frame)
                frame.loc[chosen, f"sig_{name}"] = predictor(frame[chosen], frame.loc[chosen, f"mu_{name}"].to_numpy())
        rows = model.score_term(frame, term, spec)
        for name in output:
            output[name].append(row_scores(rows, name, spec))
    return {name: pd.concat(parts) for name, parts in output.items()}


for column in ("h_vol", "h_pair_vol", "h_course_any_vol", "course_prev_spread"):
    base["log_" + column] = np.log(base[column].clip(lower=0.02))
base["log_pair_n"] = np.log1p(base["h_pair_n"].fillna(0.0))
base["log_course_n"] = np.log1p(base["h_course_n"].fillna(0.0))
volatility = ["log_h_vol", "log_h_pair_vol", "log_h_course_any_vol"]
depth = ["h_missing", "log_pair_n", "log_course_n", "prev_had_seats"]
SPREADS = {
    "+ log volatility": model.SPREAD_COLUMNS + volatility,
    "+ log depth": model.SPREAD_COLUMNS + depth,
    "+ log volatility and depth": model.SPREAD_COLUMNS + volatility + depth,
}
for name, columns in SPREADS.items():
    other = with_sigma(columns)
    show("spread " + name, ref, other)
    print(summary(other).round(3).to_string(index=False), flush=True)
other = with_sigma(model.SPREAD_COLUMNS + volatility + depth, kind="trees")
show("spread boosted trees", ref, other)
print(summary(other).round(3).to_string(index=False), flush=True)

# Calibrate on recent terms only (weighted conformal, Barber et al. 2023).
print("--- conformal windows", flush=True)


def recent(last):
    output = {"min": [], "median": []}
    for term in EVAL_TERMS:
        frame = base[(base["tidx"] <= term) & (base["tidx"] >= term - last)]
        rows = model.score_term(frame, term, spec)
        for name in output:
            output[name].append(row_scores(rows, name, spec))
    return {name: pd.concat(parts) for name, parts in output.items()}


for last in (1, 2, 3):
    other = recent(last)
    show(f"calibrate on last {last} terms", ref, other)
    print(summary(other).round(3).to_string(index=False), flush=True)

# Point forecast aligned with absolute error (Gneiting 2011): use the calibrated median.
print("--- point estimate", flush=True)
output = {"min": [], "median": []}
for term in EVAL_TERMS:
    rows = model.score_term(base, term, spec)
    calibration = rows.attrs["calibration"]
    for name in output:
        shift = model._by_group(rows, calibration, name, lambda grid, positions: np.full(len(positions), np.interp(0.5, model.LEVELS, grid)))
        rows["point_shift_" + name] = shift * rows[f"sig_{name}"].to_numpy()
        output[name].append(row_scores(rows, name, spec))
other = {name: pd.concat(parts) for name, parts in output.items()}
print(pd.concat([summary(ref), summary(other)])[["price", "MAE", "typical", "within10"]].round(3).to_string(index=False))
print(compare(ref, other, "abs_error"))
