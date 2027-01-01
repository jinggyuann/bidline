"""Whole-distribution methods for the min and median, scored on CRPS.

Production predicts a centre and a width, then reads ranges off past errors.
These methods predict the distribution itself:

  hurdle    a classifier for "price sits on the e$10 floor", plus a price model
            fitted only to sections above the floor
  quantile  one boosted model per quantile (Koenker and Bassett 1978)
  bins      a classifier over price bins: a histogram per section

Each is stored as quantiles at 101 levels, raw and after recalibration on
earlier terms (probability integral transform, Dawid 1984).

Usage: b4_distributions.py fit <method> | score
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

import common
from bossbid import features, model

CACHE = common.Path(HERE) / ".cache"
BLIND = os.environ.get("BOSS_GROUP") == "blind"
BASELINE = "baseline_blind.pkl" if BLIND else "baseline.pkl"
TAG = "blind_" if BLIND else ""
GRID = np.linspace(0.0, 1.0, 101)
FLOOR = model.FLOOR
ABOVE = 10.005
TARGETS = {"min": "min_bid", "median": "median_bid"}
BINS = np.concatenate([[np.log(ABOVE)], np.linspace(np.log(10.5), np.log(250.0), 33)])


LEVEL_SETS = {
    19: np.round(np.arange(0.05, 0.96, 0.05), 2),
    11: np.array([0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 0.975]),
    9: np.array([0.025, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95, 0.975]),
    7: np.array([0.025, 0.1, 0.3, 0.5, 0.7, 0.9, 0.975]),
    5: np.array([0.025, 0.2, 0.5, 0.8, 0.975]),
}
SIZES = {
    "small": dict(max_depth=3, learning_rate=0.08, max_iter=120, min_samples_leaf=60),
    "medium": dict(max_depth=4, learning_rate=0.05, max_iter=200, min_samples_leaf=50),
    "large": dict(max_depth=5, learning_rate=0.03, max_iter=400, min_samples_leaf=40),
    "tuned": dict(lgb=dict(n_estimators=300)),
    "fast": dict(lgb=dict(n_estimators=150, learning_rate=0.08)),
    "lean": dict(lgb=dict(n_estimators=200, learning_rate=0.06, num_leaves=16)),
    "cb": dict(cb=dict(iterations=600, learning_rate=0.06, depth=6, l2_leaf_reg=5.0)),
    "xgb": dict(xgb=dict(n_estimators=300, learning_rate=0.04, max_depth=5, min_child_weight=20, subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0)),
    "net": dict(net=dict(epochs=40)),
    "hgbsub": dict(max_depth=6, max_leaf_nodes=24, learning_rate=0.04, max_iter=300, min_samples_leaf=40, max_features=0.7),
}


def variant(method):
    """quantile, or q_<backend>_<size>_<levels> such as q_hgb_small_11."""
    if method == "quantile":
        return "lgb", None, LEVEL_SETS[19]
    _, backend, size, count = method.split("_")[:4]
    return backend, SIZES[size], LEVEL_SETS[int(count)]


def quantile_model(backend, size, level):
    from sklearn.ensemble import HistGradientBoostingRegressor

    if backend == "lgb" and size is None:
        return lgb("reg", objective="quantile", alpha=float(level), n_estimators=300)
    if "lgb" in size:
        return lgb("reg", objective="quantile", alpha=float(level), **size["lgb"])
    if backend == "lgb":
        return lgb("reg", objective="quantile", alpha=float(level), n_estimators=size["max_iter"], learning_rate=size["learning_rate"],
                   num_leaves=2 ** size["max_depth"], max_depth=size["max_depth"], min_child_samples=size["min_samples_leaf"])
    return HistGradientBoostingRegressor(loss="quantile", quantile=float(level), l2_regularization=1.0, random_state=0, **size)


def joint_quantiles(size, levels, xtr, y, xte):
    """Models that predict every quantile at once."""
    if "cb" in size:
        import catboost

        loss = "MultiQuantile:alpha=" + ",".join(f"{level:g}" for level in levels)
        return catboost.CatBoostRegressor(loss_function=loss, verbose=0, thread_count=2, random_seed=0, **size["cb"]).fit(xtr, y).predict(xte)
    if "xgb" in size:
        import xgboost

        fitted = xgboost.XGBRegressor(objective="reg:quantileerror", quantile_alpha=levels, tree_method="hist", n_jobs=2, random_state=0, **size["xgb"])
        return fitted.fit(xtr, y).predict(xte)
    import torch

    torch.set_num_threads(2)
    centre, scale = float(y.mean()), float(y.std())
    x, target, test = (torch.tensor(a, dtype=torch.float32) for a in (xtr, (y - centre) / scale, xte))
    taus = torch.tensor(levels, dtype=torch.float32)
    total = np.zeros((len(xte), len(levels)))
    for seed in range(3):
        torch.manual_seed(seed)
        body = torch.nn.Sequential(torch.nn.Linear(xtr.shape[1], 128), torch.nn.SiLU(), torch.nn.Dropout(0.1),
                                   torch.nn.Linear(128, 64), torch.nn.SiLU(), torch.nn.Linear(64, len(levels)))

        def forward(inputs):
            # First output is the lowest quantile; the rest are positive steps, so quantiles can't cross.
            raw = body(inputs)
            return torch.cumsum(torch.cat([raw[:, :1], torch.nn.functional.softplus(raw[:, 1:])], dim=1), dim=1)

        optimiser = torch.optim.AdamW(body.parameters(), lr=2e-3, weight_decay=1e-2)
        generator = torch.Generator().manual_seed(seed)
        for _ in range(size["net"]["epochs"]):
            body.train()
            order = torch.randperm(len(x), generator=generator)
            for start in range(0, len(order), 256):
                batch = order[start : start + 256]
                optimiser.zero_grad()
                diff = target[batch, None] - forward(x[batch])
                torch.maximum(taus * diff, (taus - 1.0) * diff).mean().backward()
                optimiser.step()
        body.eval()
        with torch.no_grad():
            total += forward(test).numpy() * scale + centre
    return total / 3


def lgb(kind, **settings):
    import lightgbm

    base = dict(n_estimators=400, learning_rate=0.04, num_leaves=24, min_child_samples=40, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.7, reg_lambda=5.0, verbose=-1, n_jobs=2, random_state=0)
    base.update(settings)
    return (lightgbm.LGBMRegressor if kind == "reg" else lightgbm.LGBMClassifier)(**base)


def pieces(table, term):
    history, now = table[table["tidx"] < term], table[table["tidx"] == term]
    later = now["window_rank"] > features.R1W1_RANK
    if BLIND:
        spec = model.PRODUCTION
        columns = [c for c in features.LATER_NUMERIC + list(spec.add) + list(spec.blind_add) if c not in features.SAME_TERM]
        yield columns, model.without_results(history[history["window_rank"] > features.R1W1_RANK]), model.without_results(now[later])
        return
    yield features.R1_NUMERIC, history[(history["window_rank"] == features.R1W1_RANK) & (history["tidx"] >= 1)], now[~later]
    yield features.LATER_NUMERIC + list(model.PRODUCTION.add), history[history["window_rank"] > features.R1W1_RANK], now[later]


def fit_piece(method, columns, train, rows, base):
    train = train[train["had_bids"].astype(bool)]
    prep = model.fit_prep(train, columns)
    xtr, xte = model.design(prep, train), model.design(prep, rows)
    output = {}
    for name, column in TARGETS.items():
        price = train[column].to_numpy(dtype=float)
        logged = np.log(price)
        if method == "hurdle":
            above = price > ABOVE
            output[f"{name}_floor"] = lgb("clf").fit(xtr, (~above).astype(int)).predict_proba(xte)[:, 1]
            output[f"{name}_centre"] = lgb("reg").fit(xtr[above], logged[above]).predict(xte)
        elif method == "quantile" or method.startswith("q_"):
            backend, size, levels = variant(method)
            if size and ("cb" in size or "xgb" in size or "net" in size):
                stack = joint_quantiles(size, levels, xtr, logged, xte)
            else:
                stack = np.column_stack([quantile_model(backend, size, level).fit(xtr, logged).predict(xte) for level in levels])
            stack = np.sort(stack, axis=1)
            for index, level in enumerate(levels):
                output[f"{name}_q{level:.3f}"] = stack[:, index]
        elif method.startswith("r_"):
            # Quantiles of production's own unseen errors, so small models only learn the shape.
            backend, size, levels = variant(method)
            seen = train.index.isin(base.index)
            if seen.sum() < 2000:
                continue
            centre_train = base.loc[train.index[seen], f"mu_{name}"].to_numpy()
            centre_test = base.loc[rows.index, f"mu_{name}"].to_numpy()
            extra = "x" in method.split("_")[4:]
            train_matrix = np.column_stack([xtr[seen], centre_train]) if not extra else np.column_stack([xtr[seen], centre_train, base.loc[train.index[seen], f"sig_{name}"].to_numpy()])
            test_matrix = np.column_stack([xte, centre_test]) if not extra else np.column_stack([xte, centre_test, base.loc[rows.index, f"sig_{name}"].to_numpy()])
            stack = np.column_stack([quantile_model(backend, size, level).fit(train_matrix, logged[seen] - centre_train).predict(test_matrix) for level in levels])
            stack = np.sort(stack, axis=1) + centre_test[:, None]
            for index, level in enumerate(levels):
                output[f"{name}_q{level:.3f}"] = stack[:, index]
        elif method == "bins":
            classes = np.digitize(logged, BINS)
            present = np.unique(classes)
            fitted = lgb("clf", n_estimators=150, learning_rate=0.06, num_leaves=12, min_child_samples=60).fit(xtr, classes)
            chance = np.zeros((len(xte), len(BINS) + 1))
            chance[:, present] = fitted.predict_proba(xte)
            for index in range(chance.shape[1]):
                output[f"{name}_b{index:02d}"] = chance[:, index]
    return pd.DataFrame(output, index=rows.index)


def fit_term(method, term):
    table = pd.read_pickle(CACHE / "table.pkl")
    base = pd.read_pickle(CACHE / BASELINE)
    return pd.concat([fit_piece(method, columns, train, rows, base) for columns, train, rows in pieces(table, term) if len(rows)])


def interp_rows(levels, xs, ys):
    """Row-wise np.interp."""
    return np.vstack([np.interp(levels, xs[i], ys[i]) for i in range(len(xs))])


def production_quantiles(frame, terms):
    """Production's own quantiles on the 101-level grid, each term calibrated on earlier ones."""
    parts = []
    for term in terms:
        rows = model.score_term(frame, term, model.PRODUCTION)
        for name in TARGETS:
            q = common.quantiles(rows, name, GRID)
            parts.append(pd.DataFrame(q, index=rows.index, columns=[f"{name}_{i}" for i in range(len(GRID))]))
    wide = pd.concat(parts, axis=1)
    return wide.T.groupby(level=0).first().T


def raw_quantiles(method, stored, base, name):
    """Turn a method's stored output into e$ quantiles on the grid, before recalibration."""
    if method == "quantile" or method[:2] in ("q_", "r_"):
        levels = variant(method)[2]
        digits = 3 if f"{name}_q{levels[0]:.3f}" in stored else 2
        values = stored[[f"{name}_q{level:.{digits}f}" for level in levels]].to_numpy()
        # Extend the tails with the outer gaps so the grid has ends.
        low = values[:, :1] - 2.0 * (values[:, 1:2] - values[:, :1])
        high = values[:, -1:] + 2.0 * (values[:, -1:] - values[:, -2:-1])
        full = np.hstack([low, values, high])
        knots = np.concatenate([[0.0], levels, [1.0]])
        return np.maximum(np.exp(np.vstack([np.interp(GRID, knots, row) for row in full])), FLOOR)
    if method == "bins":
        chance = stored[[c for c in stored.columns if c.startswith(f"{name}_b")]].to_numpy()
        cumulative = np.hstack([np.zeros((len(chance), 1)), np.cumsum(chance, axis=1)])
        cumulative /= cumulative[:, -1:]
        edges = np.concatenate([[np.log(FLOOR), np.log(FLOOR)], BINS[1:], [np.log(400.0)]])
        edges[1] = np.log(ABOVE)
        # Class 0 is the floor: all its mass sits at e$10.
        edges_full = np.concatenate([[np.log(FLOOR)], [np.log(FLOOR)], BINS[1:], [np.log(400.0)]])
        out = np.vstack([np.interp(GRID, cumulative[i] + np.arange(cumulative.shape[1]) * 1e-12, edges_full) for i in range(len(chance))])
        return np.maximum(np.exp(out), FLOOR)
    raise ValueError(method)


def crps_of(q, actual):
    levels = common.LEVELS
    picked = q[:, np.round(levels * 100).astype(int)]
    diff = actual[:, None] - picked
    return 2.0 * np.maximum(levels * diff, (levels - 1.0) * diff).mean(axis=1)


def pit(q, actual, generator):
    """Where the outcome fell in its own predicted distribution; ties at the floor are spread evenly."""
    below = (q < actual[:, None] - 1e-9).mean(axis=1)
    at_or_below = (q <= actual[:, None] + 1e-9).mean(axis=1)
    return below + (at_or_below - below) * generator.uniform(size=len(actual))


def recalibrate(q, actual, frame, terms):
    """Remap levels per window so that past outcomes would have been uniform."""
    generator = np.random.default_rng(0)
    values = pit(q, actual, generator)
    output = q.copy()
    tidx, bucket = frame["tidx"].to_numpy(), frame["bucket"].to_numpy()
    for term in terms:
        for name in np.unique(bucket):
            now = (tidx == term) & (bucket == name)
            usable = ~np.isnan(q[:, 0])
            past = (tidx < term) & (bucket == name) & usable
            if past.sum() < 200:
                past = (tidx < term) & ((bucket == "R1W1") == (name == "R1W1")) & usable
            if not now.any() or past.sum() < 200:
                continue
            mapped = np.quantile(values[past], GRID)
            output[now] = np.vstack([np.interp(mapped, GRID, row) for row in q[now]])
    return output


def hurdle_quantiles(stored, base, name, frame):
    """Mass on the floor from the classifier, the rest from the above-floor price model."""
    actual = frame[TARGETS[name]].to_numpy(dtype=float)
    centre = stored[f"{name}_centre"].to_numpy()
    spread = frame[f"sig_{name}"].to_numpy()
    floor = np.clip(stored[f"{name}_floor"].to_numpy(), 0.0, 0.999)
    tidx, bucket = frame["tidx"].to_numpy(), frame["bucket"].to_numpy()
    above = actual > ABOVE
    score = (np.log(np.maximum(actual, FLOOR)) - centre) / spread
    output = np.full((len(frame), len(GRID)), np.nan)
    for term in common.EVAL_TERMS:
        for label in np.unique(bucket):
            now = (tidx == term) & (bucket == label)
            past = (tidx < term) & (bucket == label) & above
            if past.sum() < 100:
                past = (tidx < term) & above & ((bucket == "R1W1") == (label == "R1W1"))
            if not now.any():
                continue
            errors = np.quantile(score[past], GRID)
            share = np.clip((GRID[None, :] - floor[now, None]) / (1.0 - floor[now, None]), 0.0, 1.0)
            values = np.exp(centre[now, None] + spread[now, None] * np.interp(share, GRID, errors))
            output[now] = np.where(GRID[None, :] <= floor[now, None], FLOOR, np.maximum(values, FLOOR))
    return output


def score():
    base = pd.read_pickle(CACHE / BASELINE)
    bids = base[base["had_bids"].astype(bool)]
    evaluated = bids[bids["tidx"].isin(common.EVAL_TERMS)]
    production = production_quantiles(base, common.EVAL_TERMS).reindex(evaluated.index)
    reference, results = {}, {}
    for name in TARGETS:
        q = production[[f"{name}_{i}" for i in range(len(GRID))]].to_numpy()
        reference[name] = evaluated[["tidx", "course"]].assign(crps=crps_of(q, evaluated[TARGETS[name]].to_numpy(dtype=float)), q=list(q))
    print("production CRPS", {name: round(float(frame["crps"].mean()), 3) for name, frame in reference.items()})
    for name, frame in reference.items():
        q, actual = np.vstack(frame["q"].to_numpy()), evaluated[TARGETS[name]].to_numpy(dtype=float)
        print(f"production {name}: held80 {((actual >= q[:, 10] - 1e-9) & (actual <= q[:, 90] + 1e-9)).mean():.1%} middle-of-distribution miss {np.median(np.abs(q[:, 50] - actual)):.2f}/{np.mean(np.abs(q[:, 50] - actual)):.2f}")
    for method in sys.argv[2:] or ["hurdle", "quantile", "bins"]:
        path = CACHE / f"dist_{TAG}{method}.pkl"
        if not path.exists():
            continue
        stored = pd.read_pickle(path).reindex(bids.index)
        variants = {}
        for name in TARGETS:
            actual = bids[TARGETS[name]].to_numpy(dtype=float)
            keep = bids["tidx"].isin(common.EVAL_TERMS).to_numpy()
            if method == "hurdle":
                variants.setdefault("hurdle", {})[name] = hurdle_quantiles(stored, base, name, bids)[keep]
            elif method[:2] in ("q_", "r_"):
                raw = raw_quantiles(method, stored, base, name)
                variants.setdefault(f"{method} recalibrated", {})[name] = recalibrate(raw, actual, bids, common.EVAL_TERMS)[keep]
            else:
                raw = raw_quantiles(method, stored, base, name)
                variants.setdefault(f"{method} raw", {})[name] = raw[keep]
                variants.setdefault(f"{method} recalibrated", {})[name] = recalibrate(raw, actual, bids, common.EVAL_TERMS)[keep]
        for label, by_name in list(variants.items()) if method[:2] not in ("q_", "r_") else []:
            # Averaging quantiles of two forecasts (Vincentisation) is itself a method on trial.
            variants[f"{label} + production"] = {name: 0.5 * (q + np.vstack(reference[name]["q"].to_numpy())) for name, q in by_name.items()}
        for label, by_name in variants.items():
            other = {name: evaluated[["tidx", "course"]].assign(crps=crps_of(q, evaluated[TARGETS[name]].to_numpy(dtype=float))) for name, q in by_name.items()}
            gains = common.compare({n: f[["tidx", "course", "crps"]] for n, f in reference.items()}, other)
            held = {}
            for name, q in by_name.items():
                actual = evaluated[TARGETS[name]].to_numpy(dtype=float)
                held[name] = float(((actual >= q[:, 10] - 1e-9) & (actual <= q[:, 90] + 1e-9)).mean())
            results[label] = gains
            point = {name: float(np.median(np.abs(q[:, 50] - evaluated[TARGETS[name]].to_numpy(dtype=float)))) for name, q in by_name.items()}
            mean = {name: float(np.mean(np.abs(q[:, 50] - evaluated[TARGETS[name]].to_numpy(dtype=float)))) for name, q in by_name.items()}
            print(f"{label:34s} " + " | ".join(
                f"{n}: {e['gain_pct']:+.2f}% p={e['p']:.3f} terms {e['terms_better']}/4 held80 {held[n]:.1%} miss {point[n]:.2f}/{mean[n]:.2f}" for n, e in gains.items()), flush=True)
            pd.to_pickle({name: q for name, q in by_name.items()}, CACHE / f"distq_{TAG}{label.replace(' ', '_')}.pkl")
    pd.to_pickle(results, CACHE / f"scores_{TAG}distributions.pkl")


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        method = sys.argv[2]
        table = pd.read_pickle(CACHE / "table.pkl")
        terms = range(model.FIRST_OOS_TERM, int(table["tidx"].max()) + 1)
        parts = Parallel(n_jobs=6)(delayed(fit_term)(method, term) for term in terms)
        pd.concat(parts).to_pickle(CACHE / f"dist_{TAG}{method}.pkl")
        print("fitted", method, flush=True)
    else:
        score()
