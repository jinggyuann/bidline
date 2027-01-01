"""Quantile regression (Koenker and Bassett 1978) by boosting, conformalised
(Romano, Patterson and Candes 2019). Corrections come from earlier terms only."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "3")
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
import warnings
warnings.filterwarnings("ignore")
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor
from common import *

pd.set_option("display.width", 220)
t = table()
base = baseline()
spec = model.PRODUCTION
LEVELS_Q = {80: (0.10, 0.90), 95: (0.025, 0.975)}
FLOOR_LOG = np.log(model.FLOOR)


def one(term, family, name, level):
    history = t[(t["tidx"] < term) & t["had_bids"].astype(bool)]
    rows = t[t["tidx"] == term]
    if family == "r1":
        train = history[(history["window_rank"] == 11) & (history["tidx"] >= 1)]
        chosen = rows[rows["window_rank"] == 11]
        columns = features.R1_NUMERIC
    else:
        train = history[history["window_rank"] > 11]
        chosen = rows[rows["window_rank"] > 11]
        columns = features.LATER_NUMERIC + list(spec.add)
    if chosen.empty:
        return None
    prep = model.fit_prep(train, columns)
    fitted = HistGradientBoostingRegressor(
        loss="quantile", quantile=level, max_depth=4, learning_rate=0.05, max_iter=250, min_samples_leaf=40, l2_regularization=1.0, random_state=0
    ).fit(model.design(prep, train), train[f"log_{name}"].to_numpy())
    return term, name, level, pd.Series(fitted.predict(model.design(prep, chosen)), index=chosen.index)


jobs = [(term, family, name, level) for term in range(2, 8) for family in ("r1", "later") for name in ("min", "median") for pair in LEVELS_Q.values() for level in pair]
done = [item for item in Parallel(n_jobs=5)(delayed(one)(*job) for job in jobs) if item is not None]
frame = pd.DataFrame(index=t.index)
for _, name, level, values in done:
    column = f"q_{name}_{level}"
    if column not in frame:
        frame[column] = np.nan
    frame.loc[values.index, column] = values
frame.to_pickle(CACHE / "quantiles.pkl")

ref = score(base)
print(summary(ref).round(3).to_string(index=False), flush=True)
joined = base.join(frame)
output = {"min": [], "median": []}
for term in EVAL_TERMS:
    past = joined[(joined["tidx"] < term) & joined["had_bids"].astype(bool)]
    current = joined[(joined["tidx"] == term) & joined["had_bids"].astype(bool)]
    for name in output:
        part = pd.DataFrame(index=current.index)
        part["tidx"], part["course"], part["actual"] = current["tidx"], current["course"], current["min_bid" if name == "min" else "median_bid"]
        for coverage, (low_level, high_level) in LEVELS_Q.items():
            alpha = 1 - coverage / 100
            low = np.full(len(current), np.nan)
            high = np.full(len(current), np.nan)
            for bucket in current["bucket"].unique():
                # Conformal step: how far outside its own band each past row fell.
                own = past[past["bucket"] == bucket]
                if len(own) < model.MIN_POOL:
                    own = past[past["window_rank"] > 11]
                y = own[f"log_{name}"].to_numpy()
                errors = np.maximum(own[f"q_{name}_{low_level}"].to_numpy() - y, y - own[f"q_{name}_{high_level}"].to_numpy())
                level = min(1.0, np.ceil((len(errors) + 1) * (1 - alpha)) / len(errors))
                margin = np.quantile(errors, level)
                mask = (current["bucket"] == bucket).to_numpy()
                low[mask] = np.maximum(np.exp(current[f"q_{name}_{low_level}"].to_numpy()[mask] - margin), model.FLOOR)
                high[mask] = np.maximum(np.exp(current[f"q_{name}_{high_level}"].to_numpy()[mask] + margin), model.FLOOR)
            part[f"low{coverage}"], part[f"high{coverage}"] = low, high
        output[name].append(part)
new = {name: pd.concat(parts) for name, parts in output.items()}
for name in new:
    a = ref[name]
    b = new[name].reindex(a.index)
    for coverage in (80, 95):
        inside = ((b["actual"] >= b[f"low{coverage}"] - 1e-9) & (b["actual"] <= b[f"high{coverage}"] + 1e-9)).mean()
        width = (b[f"high{coverage}"] - b[f"low{coverage}"]).mean()
        base_inside = ((a["actual"] >= a[f"low{coverage}"] - 1e-9) & (a["actual"] <= a[f"high{coverage}"] + 1e-9)).mean()
        base_width = (a[f"high{coverage}"] - a[f"low{coverage}"]).mean()
        print(
            f"{name} {coverage}: held {base_inside:.3f} -> {inside:.3f}, width {base_width:.2f} -> {width:.2f}, "
            f"low {a[f'low{coverage}'].mean():.1f} -> {b[f'low{coverage}'].mean():.1f}, high {a[f'high{coverage}'].mean():.1f} -> {b[f'high{coverage}'].mean():.1f}, "
            f"interval score {winkler(a, coverage).mean():.2f} -> {winkler(b, coverage).mean():.2f}",
            flush=True,
        )
        gain = pd.Series(winkler(a, coverage) - winkler(b, coverage), index=a.index)
        print("   gain by term", gain.groupby(a["tidx"]).mean().round(2).to_dict(), flush=True)
pd.to_pickle(new, CACHE / "cqr_scores.pkl")
