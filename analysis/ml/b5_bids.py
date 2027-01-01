"""The bid side: who fills, and what price clears.

Tests tree classifiers for the fill chance and quantile models for the clearing
price, on the brief's own measure: the average bid needed to really win 80%,
90% and 95% of the time. Usage: b5_bids.py fit <method> | score
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(sys.argv[0]))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "science"))
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

import b4_distributions as dist
import common
from bossbid import bench, features, model

CACHE = common.Path(HERE) / ".cache"
GRID = model.LEVELS
CLEAR_LEVELS = np.array([0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 0.98])
SETTINGS = bench.SETTINGS


def fit_term(method, term):
    table = pd.read_pickle(CACHE / "table.pkl")
    backend, size, _ = dist.variant(method.replace("c_", "q_", 1) + "_7")
    parts = []
    for columns, train, rows in dist.pieces(table, term):
        if rows.empty:
            continue
        train = train[train["filled"] == 1.0]
        prep = model.fit_prep(train, columns)
        xtr, xte = model.design(prep, train), model.design(prep, rows)
        target = train["log_clearing"].to_numpy()
        stack = np.sort(np.column_stack([dist.quantile_model(backend, size, level).fit(xtr, target).predict(xte) for level in CLEAR_LEVELS]), axis=1)
        parts.append(pd.DataFrame(stack, index=rows.index, columns=[f"q{level:.2f}" for level in CLEAR_LEVELS]))
    return pd.concat(parts)


def on_grid(stored):
    values = stored.to_numpy()
    low = values[:, :1] - 2.0 * (values[:, 1:2] - values[:, :1])
    high = values[:, -1:] + 2.0 * (values[:, -1:] - values[:, -2:-1])
    knots = np.concatenate([[0.0], CLEAR_LEVELS, [1.0]])
    return np.vstack([np.interp(GRID, knots, row) for row in np.hstack([low, values, high])])


def recalibrate(q, frame):
    """Per window, remap levels so earlier terms' clearing prices would have been uniform."""
    filled = frame["filled"].to_numpy() == 1.0
    actual = frame["log_clearing"].to_numpy()
    position = np.array([np.interp(actual[i], q[i] + np.arange(len(GRID)) * 1e-9, GRID, left=0.0, right=1.0) if filled[i] else np.nan for i in range(len(q))])
    tidx, bucket = frame["tidx"].to_numpy(), frame["bucket"].to_numpy()
    output = q.copy()
    for term in common.EVAL_TERMS:
        for name in np.unique(bucket):
            now = (tidx == term) & (bucket == name)
            past = (tidx < term) & (bucket == name) & filled
            if past.sum() < 150:
                past = (tidx < term) & filled & ((bucket == "R1W1") == (name == "R1W1"))
            if now.any():
                mapped = np.quantile(position[past], GRID)
                output[now] = np.vstack([np.interp(mapped, GRID, row) for row in q[now]])
    return output


def production_clear(rows):
    calibration = rows.attrs["calibration"]
    grids = np.vstack([model._grid_for(calibration, "clear", bucket) for bucket in rows["bucket"]])
    return rows["mu_clear"].to_numpy()[:, None] + rows["sig_clear"].to_numpy()[:, None] * grids


def bids_for(fill, q, setting):
    needed = (setting - (1.0 - fill)) / np.maximum(fill, 1e-6)
    level = np.clip(needed, 0.0, 1.0)
    score = np.array([np.interp(level[i], GRID, q[i]) for i in range(len(q))])
    bids = np.where(needed <= 0.0, model.FLOOR, np.exp(score) + 0.01)
    return np.maximum(np.ceil(np.round(bids * 100.0, 6)) / 100.0, model.FLOOR)


def chance_at(fill, q, bids):
    below = np.array([np.interp(np.log(bids[i]), q[i] + np.arange(len(GRID)) * 1e-9, GRID, left=0.0, right=1.0) for i in range(len(q))])
    return (1.0 - fill) + fill * below


def measure(label, frame, fill, q):
    price = frame["price_needed"].to_numpy()
    table = np.column_stack([bids_for(fill, q, float(setting)) for setting in SETTINGS])
    won = table >= price[:, None] - 1e-9
    subsets = {
        "all": np.ones(len(frame), bool),
        "contested": BASE_FILL >= 0.5,
        "popular 1A W1": (frame["bucket"].to_numpy() == "R1A W1") & (frame["popular"].to_numpy() == 1.0),
        "FNCE101": frame["course"].to_numpy() == "FNCE101",
    }
    result = {"method": label}
    for name, mask in subsets.items():
        rates, costs = won[mask].mean(axis=0), table[mask].mean(axis=0)
        for target in (0.80, 0.90, 0.95):
            hits = np.where(rates >= target)[0]
            result[f"{name} {int(target * 100)}"] = float(costs[hits[0]]) if len(hits) else np.nan
    gaps = []
    for setting in (0.50, 0.60, 0.70, 0.80, 0.90, 0.95):
        column = int(np.argmin(np.abs(SETTINGS - setting)))
        above = table[:, column] > model.FLOOR
        gaps.append(abs(won[above, column].mean() - setting))
    result["promise gap"] = float(np.mean(gaps) * 100.0)
    clipped = np.clip(fill, 1e-6, 1 - 1e-6)
    truth = frame["filled"].to_numpy()
    result["fill log-loss"] = float(-(truth * np.log(clipped) + (1 - truth) * np.log(1 - clipped)).mean())
    result["fill AUC"] = float(roc_auc_score(truth, fill))
    # Proper score for the whole win-chance curve: Brier score of "would this bid have won" over a bid grid.
    grid_bids = np.array([10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150], dtype=float)
    brier = [np.mean((chance_at(fill, q, np.full(len(q), bid)) - (bid >= price - 1e-9)) ** 2) for bid in grid_bids]
    result["win Brier x100"] = float(np.mean(brier) * 100.0)
    return result, pd.DataFrame({"tidx": frame["tidx"].to_numpy(), "course": frame["course"].to_numpy(),
                                 "crps": np.mean([(chance_at(fill, q, np.full(len(q), bid)) - (bid >= price - 1e-9)) ** 2 for bid in grid_bids], axis=0)}, index=frame.index)


def scored(frame):
    """Calibrated fill chance and production's clearing quantiles for the evaluation terms."""
    parts, clear = [], []
    for term in common.EVAL_TERMS:
        rows = model.score_term(frame, term, model.PRODUCTION)
        clear.append(production_clear(rows))
        rows.attrs.clear()
        parts.append(rows)
    return pd.concat(parts), np.vstack(clear)


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        method = sys.argv[2]
        parts = Parallel(n_jobs=6)(delayed(fit_term)(method, term) for term in range(model.FIRST_OOS_TERM, 8))
        pd.concat(parts).to_pickle(CACHE / f"clear_{method}.pkl")
        print("fitted", method)
        sys.exit()
    base = pd.read_pickle(CACHE / "baseline.pkl")
    rows, production_q = scored(base)
    BASE_FILL = rows["p_fill"].to_numpy()
    results, per_row = [], {}
    first, per_row["production"] = measure("production", rows, BASE_FILL, production_q)
    results.append(first)
    check = bench.replay(None, model.PRODUCTION, common.EVAL_TERMS, oos=base)
    print("bench cost curve", {k: round(v, 2) for k, v in bench.cost_curve(check).items()}, "mine", round(first["all 80"], 2), round(first["all 90"], 2), round(first["all 95"], 2))

    ridge = pd.read_pickle(CACHE / "pred_main_ridge.pkl").reindex(base.index)
    fills = {}
    for name in ("hgb", "lightgbm", "xgboost", "catboost", "lightgbm_categories", "random_forest"):
        learner = pd.read_pickle(CACHE / f"pred_main_{name}.pkl").reindex(base.index)["fill"]
        fills[f"fill: {name}"] = learner
        fills[f"fill: {name} averaged with production"] = model._logit(learner.to_numpy()) * 0.5 + model._logit(base["fill_raw"].to_numpy()) * 0.5
        fills[f"fill: {name} averaged with production"] = pd.Series(1.0 / (1.0 + np.exp(-fills[f"fill: {name} averaged with production"])), index=base.index)
    fill_rows = {}
    for label, raw in fills.items():
        changed = base.assign(fill_raw=raw)
        new_rows, _ = scored(changed)
        fill_rows[label] = new_rows["p_fill"].to_numpy()
        entry, per_row[label] = measure(label, rows, fill_rows[label], production_q)
        results.append(entry)
    clears = {}
    for path in sorted(CACHE.glob("clear_*.pkl")):
        label = "clearing: " + path.stem[len("clear_"):]
        stored = pd.read_pickle(path).reindex(base.index)
        q = recalibrate(on_grid(stored), base.assign(bucket=model.bucket_of(base["window_rank"])))
        clears[label] = q[base.index.get_indexer(rows.index)]
        entry, per_row[label] = measure(label, rows, BASE_FILL, clears[label])
        results.append(entry)
        both = "fill: lightgbm averaged with production"
        entry, per_row[label + " + " + both] = measure(label + " + " + both, rows, fill_rows[both], clears[label])
        results.append(entry)
        mixed = 0.5 * (clears[label] + production_q)
        entry, per_row[label + " averaged with production"] = measure(label + " averaged with production", rows, BASE_FILL, mixed)
        results.append(entry)
    frame = pd.DataFrame(results).set_index("method")
    pd.set_option("display.width", 260)
    print(frame.round(3).to_string())
    for label, other in per_row.items():
        if label != "production":
            entry = common.compare({"win": per_row["production"]}, {"win": other})["win"]
            print(f"{label:70s} win-chance score {entry['gain_pct']:+.2f}% p={entry['p']:.3f} terms {entry['terms_better']}/4")
    pd.to_pickle({"table": frame, "rows": per_row}, CACHE / "scores_bids.pkl")
