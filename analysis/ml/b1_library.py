"""Walk every learner forward and store its predictions for later comparison.

Usage: b1_library.py [family] [learner ...]. Families: main (R1W1 and later
windows with this term's results) and blind (later windows without them).
"""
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
from joblib import Parallel, delayed

import common
import learners
from bossbid import features, model

CACHE = common.Path(HERE) / ".cache"
SPEC = model.PRODUCTION


def tasks(train, rows, family):
    if family == "r1":
        columns = features.R1_NUMERIC
    elif family == "later":
        columns = features.LATER_NUMERIC + list(SPEC.add)
    else:
        columns = [c for c in features.LATER_NUMERIC + list(SPEC.add) + list(SPEC.blind_add) if c not in features.SAME_TERM]
    bids = train["had_bids"].astype(bool).to_numpy()
    filled = train["filled"].to_numpy() == 1.0
    return columns, {
        "median": ("reg", bids, train["log_median"].to_numpy()),
        "gap": ("reg", bids, (train["log_median"] - train["log_min"]).to_numpy()),
        "clear": ("reg", filled, train["log_clearing"].to_numpy()),
        "fill": ("clf", np.ones(len(train), bool), train["filled"].to_numpy()),
    }


def walk(name, group):
    try:
        return _walk(name, group)
    except Exception as error:
        return f"FAILED {name}: {error!r}", 0.0


def _walk(name, group):
    started = time.time()
    table = pd.read_pickle(CACHE / "table.pkl")
    table["dept"], _ = features.course_group(table["course"])
    learner = learners.LEARNERS[name]
    parts = []
    for term in range(model.FIRST_OOS_TERM, int(table["tidx"].max()) + 1):
        history, now = table[table["tidx"] < term], table[table["tidx"] == term]
        later = now["window_rank"] > features.R1W1_RANK
        if group == "main":
            pieces = [("r1", history[(history["window_rank"] == features.R1W1_RANK) & (history["tidx"] >= 1)], now[~later]),
                      ("later", history[history["window_rank"] > features.R1W1_RANK], now[later])]
        else:
            pieces = [("blind", model.without_results(history[history["window_rank"] > features.R1W1_RANK]), model.without_results(now[later]))]
        for family, train, rows in pieces:
            if rows.empty:
                continue
            columns, jobs = tasks(train, rows, family)
            prep = model.fit_prep(train, columns)
            xtr, xte = model.design(prep, train), model.design(prep, rows)
            output = pd.DataFrame(index=rows.index)
            for target, (kind, mask, y) in jobs.items():
                output[target] = learner(kind, xtr[mask], y[mask], xte, train[mask], rows)
            parts.append(output)
    pd.concat(parts).to_pickle(CACHE / f"pred_{group}_{name}.pkl")
    return name, time.time() - started


if __name__ == "__main__":
    group = sys.argv[1]
    names = sys.argv[2:] or list(learners.LEARNERS)
    for name, seconds in Parallel(n_jobs=7)(delayed(walk)(name, group) for name in names):
        print(f"done {group} {name} {seconds:.0f}s", flush=True)
