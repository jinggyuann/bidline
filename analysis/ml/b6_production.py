"""Check the production implementation against the trials, on the trial's own score."""
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(sys.argv[0]))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "science"))
import numpy as np
import pandas as pd

import common
from bossbid import bench, model

CACHE = common.Path(HERE) / ".cache"
OLD = model.with_spec(model.PRODUCTION, quantile_prices=False, fill_trees=0.0)


def scores(frame, spec):
    output = {"min": [], "median": []}
    for term in common.EVAL_TERMS:
        rows = model.score_term(frame, term, spec)
        bids = rows[rows["had_bids"].astype(bool)]
        bids.attrs.update(rows.attrs)
        for name in output:
            actual = bids["min_bid" if name == "min" else "median_bid"].to_numpy(dtype=float)
            q = model.quantiles(bids, name, common.LEVELS)
            diff = actual[:, None] - q
            point = model.typical(bids, name)
            part = pd.DataFrame({"tidx": bids["tidx"], "course": bids["course"], "crps": 2.0 * np.maximum(common.LEVELS * diff, (common.LEVELS - 1.0) * diff).mean(axis=1), "abs_error": np.abs(point - actual)})
            for coverage in (0.80, 0.95):
                low, high = model.price_range(bids, name, coverage)
                part[f"inside{int(coverage * 100)}"] = (actual >= low - 1e-9) & (actual <= high + 1e-9)
                part[f"width{int(coverage * 100)}"] = high - low
            output[name].append(part)
    return {name: pd.concat(parts) for name, parts in output.items()}


def report(label, old, new):
    for column in ("crps", "abs_error"):
        gains = common.compare(old, new, column)
        print(f"{label:10s} {column:9s} " + " | ".join(f"{n}: {e['base']:.3f} -> {e['new']:.3f} ({e['gain_pct']:+.2f}%, p={e['p']:.3f}, terms {e['terms_better']}/4)" for n, e in gains.items()))
    for name in ("min", "median"):
        print(f"{label:10s} {name:6s} typical miss {old[name]['abs_error'].median():.2f} -> {new[name]['abs_error'].median():.2f}; "
              f"80% held {old[name]['inside80'].mean():.1%} -> {new[name]['inside80'].mean():.1%} width {old[name]['width80'].mean():.1f} -> {new[name]['width80'].mean():.1f}; "
              f"95% held {old[name]['inside95'].mean():.1%} -> {new[name]['inside95'].mean():.1%} width {old[name]['width95'].mean():.1f} -> {new[name]['width95'].mean():.1f}")
    return {column: common.compare(old, new, column) for column in ("crps", "abs_error")}


if __name__ == "__main__":
    table = common.table()
    results = {}
    for label, walk, cached in (("entered", model.walk_forward, "baseline.pkl"), ("blind", model.walk_forward_blind, "baseline_blind.pkl")):
        old = pd.read_pickle(CACHE / cached)
        path = CACHE / f"production_new_{label}.pkl"
        if not path.exists():
            started = time.time()
            walk(table, model.PRODUCTION).to_pickle(path)
            print(f"{label} walk-forward {time.time() - started:.0f}s", flush=True)
        new = pd.read_pickle(path)
        results[label] = report(label, scores(old, OLD), scores(new, model.PRODUCTION))
        if label == "entered":
            for name, frame, spec in (("old", old, OLD), ("new", new, model.PRODUCTION)):
                rows = bench.replay(table, spec, common.EVAL_TERMS, frame)
                contested = rows[rows["p_fill"] >= 0.5]
                popular = rows[(rows["bucket"] == "R1A W1") & (rows["popular"] == 1.0)]
                print(name, "cost all", {k: round(v, 2) for k, v in bench.cost_curve(rows).items()}, "contested", {k: round(v, 2) for k, v in bench.cost_curve(contested).items()},
                      "popular 1A W1", {k: round(v, 2) for k, v in bench.cost_curve(popular).items()}, "log-loss", round(bench.log_loss_fill(rows), 4), "promise gap", round(bench.calibration_gap(rows), 2))
    pd.to_pickle(results, CACHE / "scores_production.pkl")
