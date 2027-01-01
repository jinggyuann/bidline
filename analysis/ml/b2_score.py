"""Score every stored learner against the production model on the same rows.

Three uses of each learner are scored: alone, in place of the boosted trees
(30% ridge, 70% learner, as production does), and added to production as an
equal partner. The ranges keep production's widths, so only accuracy changes.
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

import common
from bossbid import features, model

CACHE = common.Path(HERE) / ".cache"
GROUP = sys.argv[1] if len(sys.argv) > 1 else "main"
BASE = pd.read_pickle(CACHE / ("baseline.pkl" if GROUP == "main" else "baseline_blind.pkl"))
EVAL = BASE["tidx"].isin(common.EVAL_TERMS)


def load(name):
    return pd.read_pickle(CACHE / f"pred_{GROUP}_{name}.pkl").reindex(BASE.index)


def prices(median, gap, frame=BASE):
    """Apply production's finishing steps: the R1W1 anchor and min = median - gap."""
    median = np.asarray(median, dtype=float).copy()
    is_r1 = frame["window_rank"].to_numpy() == features.R1W1_RANK
    anchor = frame["log_anchor_median"].to_numpy()
    known = is_r1 & ~np.isnan(anchor)
    median[known] = 0.5 * anchor[known] + 0.5 * median[known]
    return median, median - np.clip(np.asarray(gap, dtype=float), 0.0, None)


def with_prices(median, low):
    frame = BASE.copy()
    frame["mu_median"], frame["mu_min"] = median, low
    return frame


def evaluate(name):
    ridge, learner = load("ridge"), load(name)
    result = {"learner": name}
    variants = {
        "alone": prices(learner["median"], learner["gap"]),
        "swap": prices(0.3 * ridge["median"] + 0.7 * learner["median"], 0.3 * ridge["gap"] + 0.7 * learner["gap"]),
    }
    swap_median, swap_min = variants["swap"]
    variants["added"] = (0.5 * (BASE["mu_median"].to_numpy() + swap_median), 0.5 * (BASE["mu_min"].to_numpy() + swap_min))
    for label, (median, low) in variants.items():
        gains = common.compare(BASE_SCORES, common.score(with_prices(median, low)))
        for price in ("min", "median"):
            entry = gains[price]
            result[f"{label}_{price}"] = entry["gain_pct"]
            result[f"{label}_{price}_p"] = entry["p"]
            result[f"{label}_{price}_terms"] = entry["terms_better"]
    filled = (BASE["filled"] == 1.0) & EVAL
    actual = BASE.loc[filled, "log_clearing"]
    result["clear_alone"] = float(np.sqrt(((actual - learner.loc[filled, "clear"]) ** 2).mean()))
    result["clear_swap"] = float(np.sqrt(((actual - 0.5 * ridge.loc[filled, "clear"] - 0.5 * learner.loc[filled, "clear"]) ** 2).mean()))
    chance = np.clip(learner.loc[EVAL, "fill"].to_numpy(), 1e-6, 1 - 1e-6)
    truth = BASE.loc[EVAL, "filled"].to_numpy()
    result["fill_logloss"] = float(-(truth * np.log(chance) + (1 - truth) * np.log(1 - chance)).mean())
    result["fill_auc"] = float(roc_auc_score(truth, chance))
    return result


BASE_SCORES = common.score(BASE)

if __name__ == "__main__":
    names = sys.argv[2:] or sorted(path.name[len(f"pred_{GROUP}_"):-4] for path in CACHE.glob(f"pred_{GROUP}_*.pkl"))
    filled = (BASE["filled"] == 1.0) & EVAL
    truth = BASE.loc[EVAL, "filled"].to_numpy()
    chance = np.clip(BASE.loc[EVAL, "fill_raw"].to_numpy(), 1e-6, 1 - 1e-6)
    print("production: clearing error %.4f, fill log-loss %.4f, AUC %.4f" % (
        float(np.sqrt(((BASE.loc[filled, "log_clearing"] - BASE.loc[filled, "mu_clear"]) ** 2).mean())),
        float(-(truth * np.log(chance) + (1 - truth) * np.log(1 - chance)).mean()), roc_auc_score(truth, chance)))
    rows = pd.DataFrame(Parallel(n_jobs=10)(delayed(evaluate)(name) for name in names)).set_index("learner")
    rows.to_pickle(CACHE / f"scores_{GROUP}.pkl")
    pd.set_option("display.width", 250)
    shown = rows[[c for c in rows.columns if not c.endswith("_p") and not c.endswith("_terms")]]
    print(shown.sort_values("swap_median", ascending=False).round(3).to_string())
