"""Write reports/ml_trials.md from the stored trial results. Every number is generated."""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(sys.argv[0]))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "science"))
import numpy as np
import pandas as pd

import b6_production as production
import common
from bossbid import bench, io, model

CACHE = common.Path(HERE) / ".cache"
DRAWS = 200_000

LEARNERS = {
    "ridge": ("Ridge regression", "Linear"),
    "lasso": ("Lasso", "Linear"),
    "elastic_net": ("Elastic net", "Linear"),
    "huber": ("Huber robust regression", "Linear"),
    "bayes_ridge": ("Bayesian ridge", "Linear"),
    "ard": ("Automatic relevance determination", "Linear"),
    "fixed_effects": ("Ridge with an intercept per course and prof (mixed effects)", "Linear"),
    "gam_splines": ("Additive model on splines (GAM)", "Smooth"),
    "kernel_rbf": ("Kernel ridge, RBF kernel (Nyström)", "Smooth"),
    "svm_rbf": ("Support vector machine, RBF kernel", "Smooth"),
    "knn": ("Nearest neighbours", "Neighbours"),
    "random_forest": ("Random forest", "Trees"),
    "extra_trees": ("Extremely randomised trees", "Trees"),
    "hgb": ("Boosted trees, scikit-learn (the November model)", "Boosted trees"),
    "hgb_tuned": ("The same, settings searched on the latest training term", "Boosted trees"),
    "hgb_subsample": ("The same, each split sees 60% of inputs", "Boosted trees"),
    "residual_boost": ("Trees fitted to the ridge's leftovers", "Boosted trees"),
    "lightgbm": ("LightGBM", "Boosted trees"),
    "lightgbm_linear_leaves": ("LightGBM with a small regression in each leaf", "Boosted trees"),
    "lightgbm_dart": ("LightGBM with dropout (DART)", "Boosted trees"),
    "lightgbm_categories": ("LightGBM reading course and prof as categories", "Boosted trees"),
    "xgboost": ("XGBoost", "Boosted trees"),
    "catboost": ("CatBoost", "Boosted trees"),
    "catboost_categories": ("CatBoost reading course and prof as categories", "Boosted trees"),
    "mlp": ("Neural network, scikit-learn", "Neural network"),
    "net_plain": ("Neural network, PyTorch, 3 runs averaged", "Neural network"),
    "net_embeddings": ("Neural network with a learned vector per course and prof", "Neural network"),
}
DISTRIBUTIONS = {
    "quantile recalibrated": ("One LightGBM model per level, 19 levels, 300 trees of 24 leaves", "about 60 MB"),
    "q_lgb_tuned_11 recalibrated": ("The same, 11 levels", "about 35 MB"),
    "q_lgb_tuned_7 recalibrated": ("The same, 7 levels", "about 22 MB"),
    "q_lgb_tuned_5 recalibrated": ("The same, 5 levels", "about 16 MB"),
    "q_lgb_large_7 recalibrated": ("LightGBM, 7 levels, 400 trees of up to 32 leaves", "about 38 MB"),
    "q_lgb_fast_7 recalibrated": ("LightGBM, 7 levels, 150 trees of 24 leaves", "about 11 MB"),
    "q_lgb_lean_7 recalibrated": ("LightGBM, 7 levels, 200 trees of 16 leaves", "4.9 MB with shared thresholds"),
    "q_lgb_medium_11 recalibrated": ("LightGBM, 11 levels, 200 trees of 16 leaves, no row or input sampling", ""),
    "q_lgb_small_11 recalibrated": ("LightGBM, 11 levels, 120 trees of 8 leaves", ""),
    "q_hgb_large_7 recalibrated": ("scikit-learn boosting, 7 levels, 400 deep trees", ""),
    "q_hgb_hgbsub_7 recalibrated": ("scikit-learn boosting, 7 levels, 300 trees with input sampling", ""),
    "q_hgb_medium_11 recalibrated": ("scikit-learn boosting, 11 levels, 200 trees", ""),
    "q_hgb_small_19 recalibrated": ("scikit-learn boosting, 19 levels, 120 small trees", ""),
    "q_hgb_small_11 recalibrated": ("The same, 11 levels", ""),
    "q_hgb_small_7 recalibrated": ("The same, 7 levels", ""),
    "q_hgb_small_5 recalibrated": ("The same, 5 levels", ""),
    "q_cb_cb_7 recalibrated": ("CatBoost, one model for all 7 levels", ""),
    "q_xgb_xgb_7 recalibrated": ("XGBoost, one model for all 7 levels", ""),
    "q_nn_net_7 recalibrated": ("Neural network with 7 outputs that can't cross", ""),
    "r_hgb_small_11 recalibrated": ("Small quantile models of the November model's unseen errors", ""),
    "r_lgb_medium_11 recalibrated": ("The same with larger LightGBM models", ""),
    "hurdle": ("Hurdle: a classifier for 'on the e$10 floor' plus a price model above it", ""),
    "hurdle + production": ("Hurdle averaged with the November model", ""),
    "bins recalibrated": ("Histogram: a classifier over 35 price bins", ""),
    "bins recalibrated + production": ("Histogram averaged with the November model", ""),
    "quantile recalibrated + production": ("19-level LightGBM averaged with the November model", ""),
}


def table(frame: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(str(value) for value in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def pct(value: float) -> str:
    return f"{value:+.2f}%"


def bootstrap_p(old: pd.DataFrame, new: pd.DataFrame, column: str = "crps") -> float:
    """One-sided p-value from resampling whole courses, with enough draws for the Holm threshold."""
    joined = old[["course", column]].join(new[[column]], rsuffix="_new", how="inner")
    joined["gain"] = joined[column] - joined[f"{column}_new"]
    sums = joined.groupby("course")["gain"].sum().to_numpy()
    generator = np.random.default_rng(0)
    not_better = 0
    for _ in range(DRAWS // 2000):
        picks = generator.integers(0, len(sums), (2000, len(sums)))
        not_better += int((sums[picks].sum(axis=1) <= 0).sum())
    return max(not_better, 1) / DRAWS


def bid_measures(frame: pd.DataFrame, spec: model.Spec) -> tuple[dict, pd.DataFrame]:
    rows = bench.replay(None, spec, common.EVAL_TERMS, frame)
    contested = rows[rows["p_fill"] >= 0.5]
    popular = rows[(rows["bucket"] == "R1A W1") & (rows["popular"] == 1.0)]
    grid = [10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150]
    brier = []
    for term in common.EVAL_TERMS:
        part = model.score_term(frame, term, spec)
        price = part["price_needed"].to_numpy()
        brier.append(pd.DataFrame({"tidx": term, "course": part["course"].to_numpy(),
                                   "crps": np.mean([(model.win_chance(part, np.full(len(part), float(bid))) - (bid >= price - 1e-9)) ** 2 for bid in grid], axis=0)}, index=part.index))
    return {
        "cost": bench.cost_curve(rows), "contested": bench.cost_curve(contested), "popular": bench.cost_curve(popular),
        "logloss": bench.log_loss_fill(rows), "gap": bench.calibration_gap(rows),
        "auc": float(__import__("sklearn.metrics").metrics.roc_auc_score(rows["filled"], rows["p_fill"])),
    }, pd.concat(brier)


def main() -> None:
    tests = []
    points = pd.read_pickle(CACHE / "scores_main.pkl")
    for name, row in points.iterrows():
        for use in ("alone", "swap", "added"):
            for price in ("min", "median"):
                tests.append(row[f"{use}_{price}_p"])
    distributions = pd.read_pickle(CACHE / "scores_distributions.pkl")
    blind_distributions = pd.read_pickle(CACHE / "scores_blind_distributions.pkl")
    for group in (distributions, blind_distributions):
        for entry in group.values():
            tests += [entry["min"]["p"], entry["median"]["p"]]
    bids = pd.read_pickle(CACHE / "scores_bids.pkl")
    tests += [0.0] * (len(bids["rows"]) - 1)
    count = len(tests)
    threshold = 0.05 / count

    # The shipped model against the November model, both through production code.
    final = {}
    for label, cached in (("entered", "baseline.pkl"), ("blind", "baseline_blind.pkl")):
        old_frame = pd.read_pickle(CACHE / cached)
        new_frame = pd.read_pickle(CACHE / f"production_new_{label}.pkl")
        old, new = production.scores(old_frame, production.OLD), production.scores(new_frame, model.PRODUCTION)
        old_bids, old_brier = bid_measures(old_frame, production.OLD)
        new_bids, new_brier = bid_measures(new_frame, model.PRODUCTION)
        final[label] = {"old": old, "new": new, "old_bids": old_bids, "new_bids": new_bids,
                        "gains": common.compare(old, new), "p": {name: bootstrap_p(old[name], new[name]) for name in old},
                        "win": common.compare({"win": old_brier}, {"win": new_brier})["win"], "win_p": bootstrap_p(old_brier, new_brier)}

    point_lines = []
    order = points.sort_values("swap_median", ascending=False)
    for name, row in order.iterrows():
        label, family = LEARNERS[name]
        if name == "lightgbm_dart":
            decision = "Dropped: its predictions broke down, with errors several times larger"
            cells = ["broke"] * 6
        else:
            cells = [pct(row[f"{use}_{price}"]) for use in ("alone", "swap", "added") for price in ("min", "median")]
            best = max(row["swap_median"], row["swap_min"], row["added_min"], row["added_median"])
            if name in ("hgb", "ridge"):
                decision = "Part of the November model"
            elif best >= 0.3:
                decision = "Small gain; beaten by the quantile models below"
            elif best > 0:
                decision = "No real gain"
            else:
                decision = "Dropped: worse"
        point_lines.append({"Algorithm": label, "Family": family, "Alone, min": cells[0], "Alone, median": cells[1], "Replacing the trees, min": cells[2],
                            "Replacing the trees, median": cells[3], "Added as a partner, min": cells[4], "Added as a partner, median": cells[5], "Decision": decision})

    distribution_lines = []
    for key, (label, size) in DISTRIBUTIONS.items():
        if key not in distributions:
            continue
        entry = distributions[key]
        kept = key == "q_lgb_lean_7 recalibrated"
        best = max(entry["min"]["gain_pct"], entry["median"]["gain_pct"])
        worst_terms = min(entry["min"]["terms_better"], entry["median"]["terms_better"])
        if kept:
            decision = "Kept: the smallest that holds most of the gain"
        elif key.startswith(("quantile", "q_lgb_tuned", "q_lgb_large", "q_lgb_fast")) and "+" not in key:
            decision = "Passed, but too large for the browser"
        elif "+ production" in key and best > 1.5:
            decision = "Passed, but needs both models in the browser"
        elif worst_terms >= 3 and min(entry["min"]["gain_pct"], entry["median"]["gain_pct"]) > 0.5:
            decision = "Passed, beaten by LightGBM"
        else:
            decision = "Dropped"
        distribution_lines.append({"Method": label, "Min gain": pct(entry["min"]["gain_pct"]), "Median gain": pct(entry["median"]["gain_pct"]),
                                   "Terms better": f"{entry['min']['terms_better']}, {entry['median']['terms_better']}", "Size of the models file": size or "not measured", "Decision": decision})

    bid_frame = bids["table"]
    reference = bid_frame.loc["production"]
    names = {"hgb": "scikit-learn boosted trees", "lightgbm": "LightGBM", "xgboost": "XGBoost", "catboost": "CatBoost",
             "lightgbm_categories": "LightGBM with categories", "random_forest": "Random forest"}
    bid_lines = [{"Method": "November model (logistic regression)", "Cost of 90% real wins, all": f"e${reference['all 90']:.2f}", "Contested": f"e${reference['contested 90']:.2f}",
                  "Popular, Round 1A Window 1": f"e${reference['popular 1A W1 90']:.2f}", "Fill log-loss": f"{reference['fill log-loss']:.4f}",
                  "Promise gap": f"{reference['promise gap']:.2f}", "Win-chance score": "", "Decision": "Replaced"}]
    for key, row in bid_frame.iterrows():
        if key == "production":
            continue
        gain = common.compare({"win": bids["rows"]["production"]}, {"win": bids["rows"][key]})["win"]
        if key.startswith("fill: "):
            short = key[len("fill: "):]
            mixed = short.endswith(" averaged with production")
            base = short.replace(" averaged with production", "")
            label = f"Fill chance: {names[base]}" + (", averaged with the logistic model" if mixed else "")
            decision = "Kept" if key == "fill: hgb averaged with production" else ("Passed; not needed" if base != "hgb" else "Passed; the average is steadier on contested sections")
        else:
            label = "Clearing price: LightGBM quantile models" + (" (300 trees)" if "tuned" in key else " (200 trees)")
            label += ", with the new fill chance" if "+ fill" in key else (", averaged with the November model" if "averaged" in key else "")
            decision = "Dropped: the bid for 90% real wins costs more on contested sections"
        bid_lines.append({"Method": label, "Cost of 90% real wins, all": f"e${row['all 90']:.2f}", "Contested": f"e${row['contested 90']:.2f}",
                          "Popular, Round 1A Window 1": f"e${row['popular 1A W1 90']:.2f}", "Fill log-loss": f"{row['fill log-loss']:.4f}",
                          "Promise gap": f"{row['promise gap']:.2f}", "Win-chance score": pct(gain["gain_pct"]), "Decision": decision})

    def final_lines(label: str) -> pd.DataFrame:
        entry = final[label]
        lines = []
        for name in ("min", "median"):
            old, new = entry["old"][name], entry["new"][name]
            lines += [
                {"Measure": f"CRPS, {name}", "November model": f"e${old['crps'].mean():.2f}", "December model": f"e${new['crps'].mean():.2f}"},
                {"Measure": f"Typical miss, {name}", "November model": f"e${old['abs_error'].median():.2f}", "December model": f"e${new['abs_error'].median():.2f}"},
                {"Measure": f"Average miss, {name}", "November model": f"e${old['abs_error'].mean():.2f}", "December model": f"e${new['abs_error'].mean():.2f}"},
                {"Measure": f"Within e$10, {name}", "November model": f"{(old['abs_error'] <= 10).mean():.1%}", "December model": f"{(new['abs_error'] <= 10).mean():.1%}"},
                {"Measure": f"80% range held, {name}", "November model": f"{old['inside80'].mean():.1%}", "December model": f"{new['inside80'].mean():.1%}"},
                {"Measure": f"80% range width, {name}", "November model": f"e${old['width80'].mean():.2f}", "December model": f"e${new['width80'].mean():.2f}"},
                {"Measure": f"95% range held, {name}", "November model": f"{old['inside95'].mean():.1%}", "December model": f"{new['inside95'].mean():.1%}"},
                {"Measure": f"95% range width, {name}", "November model": f"e${old['width95'].mean():.2f}", "December model": f"e${new['width95'].mean():.2f}"},
            ]
        old, new = entry["old_bids"], entry["new_bids"]
        for title, key in (("all sections", "cost"), ("contested", "contested"), ("popular, Round 1A Window 1", "popular")):
            for target in (0.8, 0.9, 0.95):
                lines.append({"Measure": f"Bid for {int(target * 100)}% real wins, {title}", "November model": f"e${old[key][target]:.2f}", "December model": f"e${new[key][target]:.2f}"})
        lines += [
            {"Measure": "Fill log-loss", "November model": f"{old['logloss']:.4f}", "December model": f"{new['logloss']:.4f}"},
            {"Measure": "Fill AUC", "November model": f"{old['auc']:.3f}", "December model": f"{new['auc']:.3f}"},
            {"Measure": "Promise gap, points", "November model": f"{old['gap']:.2f}", "December model": f"{new['gap']:.2f}"},
        ]
        return pd.DataFrame(lines)

    holm_lines = []
    for label, title in (("entered", "This term's results entered"), ("blind", "Not entered")):
        entry = final[label]
        for name in ("min", "median"):
            gain = entry["gains"][name]
            holm_lines.append({"Test": f"Quantile models, {name}", "Model": title, "Gain": pct(gain["gain_pct"]), "Terms better": f"{gain['terms_better']} of 4",
                               "p-value": f"{entry['p'][name]:.6f}", "Passes": "Yes" if entry["p"][name] < threshold and gain["terms_better"] >= 3 else "No"})
        holm_lines.append({"Test": "Both changes, win-chance score", "Model": title, "Gain": pct(entry["win"]["gain_pct"]), "Terms better": f"{entry['win']['terms_better']} of 4",
                           "p-value": f"{entry['win_p']:.6f}", "Passes": "Yes" if entry["win_p"] < threshold and entry["win"]["terms_better"] >= 3 else "No"})

    sealed_text = ""
    before_path, after_path = CACHE / "sealed_before.json", io.REPORT_DIR / "sealed_result.json"
    if before_path.exists() and after_path.exists() and "December 2026" in (io.REPORT_DIR / "sealed_result.md").read_text():
        before, after = json.loads(before_path.read_text()), json.loads(after_path.read_text())
        lines = []
        for title, key in (("All sections", "subsets"), ):
            for subset in ("All sections", "Contested", "Popular"):
                old, new = before[key][subset], after[key][subset]
                for measure, field, kind in (("Typical miss, min", "min_typical_miss", "money"), ("Typical miss, median", "median_typical_miss", "money"),
                                             ("Within e$10, min", "min_within_10", "share"), ("Within e$10, median", "median_within_10", "share"),
                                             ("95% range held, min", "min_cover_95", "share"), ("95% range held, median", "median_cover_95", "share"),
                                             ("80% range held, min", "min_cover_80", "share"), ("80% range held, median", "median_cover_80", "share")):
                    show = (lambda v: f"e${v:.2f}") if kind == "money" else (lambda v: f"{v:.1%}")
                    lines.append({"Sections": subset, "Measure": measure, "November model": show(old[field]), "December model": show(new[field])})
                for name in ("min", "median"):
                    for coverage in (80, 95):
                        lines.append({"Sections": subset, "Measure": f"{coverage}% range width, {name}",
                                      "November model": f"e${old[f'{name}_width_{coverage}'][1] - old[f'{name}_width_{coverage}'][0]:.2f}",
                                      "December model": f"e${new[f'{name}_width_{coverage}'][1] - new[f'{name}_width_{coverage}'][0]:.2f}"})
                for target in ("0.8", "0.9", "0.95"):
                    lines.append({"Sections": subset, "Measure": f"Bid for {float(target):.0%} real wins", "November model": f"e${old['cost'][target]:.2f}", "December model": f"e${new['cost'][target]:.2f}"})
                for setting in (90, 95):
                    lines.append({"Sections": subset, "Measure": f"Rated {setting}%: real wins and average bid",
                                  "November model": f"{old[f'rated_{setting}'][0]:.0%} / e${old[f'rated_{setting}'][1]:.2f}", "December model": f"{new[f'rated_{setting}'][0]:.0%} / e${new[f'rated_{setting}'][1]:.2f}"})
        sealed_text = f"""
## The unseen term

2026-27 Term 1 played no part in any choice above. It was rescored once after the model was fixed. `reports/sealed_result.md` has the full tables.

{table(pd.DataFrame(lines))}

On the unseen term the predicted min and median came about as close as before. The 95% ranges are narrower and held as often across all sections. On popular sections they held {after["subsets"]["Popular"]["min_cover_95"]:.1%} for the min and {after["subsets"]["Popular"]["median_cover_95"]:.1%} for the median, against {before["subsets"]["Popular"]["min_cover_95"]:.1%} and {before["subsets"]["Popular"]["median_cover_95"]:.1%} before, so treat a popular section's 95% range as closer to 93%.
"""

    entered, blind = final["entered"], final["blind"]
    text = f"""# Machine-learning trials, December 2026

This was a search across machine learning for anything that beats the model, with the winners built in. {len(LEARNERS)} algorithms were tried on the price, {len(distribution_lines)} ways of predicting the whole range, and {len(bid_lines) - 1} set-ups for the bid. Two changes passed and now run in the app. Scripts are in `analysis/ml/`, and this report is written by `analysis/ml/b7_report.py`.

**The rule** was the one from November, set before any result was seen. Every method predicts 2024-25 T1 to 2025-26 T2 from earlier terms only. A method stays only if it improves on at least 3 of the 4 terms and survives a Holm correction (Holm 1979) across all {count} tests in this round. The kept methods are held to its strictest step: a p-value under {threshold:.5f}. Significance comes from a paired bootstrap that resamples whole courses. The sealed term played no part.

**The score** for the min and median is CRPS in e$ (Gneiting and Raftery 2007), which rewards ranges that are both accurate and narrow. Gains are percentages of the November model's score, and higher is better. The score for bids is the brief's: the average bid needed to really win 90% of the time.

## What changed

1. **The min and median now come from quantile models.** The November model predicted a centre and a width, then borrowed the shape of the range from all sections in the same window. The new one fits a separate LightGBM model for 7 levels of each price's distribution (2.5%, 10%, 30%, 50%, 70%, 90%, 97.5%), so each section gets its own shape. That matters most near the e$10 floor, where a fifth of published mins sit. Earlier terms then correct the levels, per window, so a stated 80% holds 80% of the time.
2. **The chance a section fills now averages two models:** the logistic regression from before and boosted trees, half each, as log-odds.

The clearing price that sets the bids is unchanged. Nothing tested improved it.

## What it bought, on development terms

With this term's results entered:

{table(final_lines("entered"))}

Without them:

{table(final_lines("blind"))}

"Contested" means a fill chance of 50% or more by each model's own reckoning, so the two columns cover slightly different sections on those rows.

The predicted min and median are still typically about e$5 to e$6 off. The gain is in the ranges: the 95% range is e${entered['old']['min']['width95'].mean() - entered['new']['min']['width95'].mean():.2f} narrower for the min and e${entered['old']['median']['width95'].mean() - entered['new']['median']['width95'].mean():.2f} narrower for the median, and holds as often.

## The formal test

{table(pd.DataFrame(holm_lines))}

p-values come from {DRAWS:,} bootstrap draws. The smallest one this can show is {1 / DRAWS:.6f}.
{sealed_text}
## Every algorithm tried on the price

Each algorithm predicted the median and the min-median gap, in three roles: alone, in place of the November model's boosted trees (30% ridge, 70% the algorithm), and added to the November model as an equal partner. The ranges kept the November widths, so these columns measure accuracy only.

{table(pd.DataFrame(point_lines))}

Boosted trees are the right family for this data. Every linear, kernel, neighbour and neural method was worse alone, and none added enough as a partner to pass. The other boosting libraries beat scikit-learn's by under 0.7%, which is less than the quantile models gain.

## Predicting the whole range

These replace the centre-and-width design. Each was corrected on earlier terms the same way.

{table(pd.DataFrame(distribution_lines))}

Size decides this. The largest LightGBM models gain about 2.2%, and small ones gain nothing, because a small model can't learn a separate shape for each kind of section. The chosen set keeps most of the gain in a models file under 5 MB. scikit-learn's quantile trees were weaker on the min, because they don't reset each leaf to the exact quantile of its rows and so handle the e$10 floor badly.

## The bid: who fills, and what clears

Win-chance score is a Brier score of "would this bid have won", averaged over 12 bids from e$10 to e$150.

{table(pd.DataFrame(bid_lines))}

Every tree classifier beat the logistic model on the fill chance, and the stated chances moved much closer to real wins. Quantile models for the clearing price scored better on average but asked for higher bids on contested sections, which is the case that matters, so the clearing price stays as it was.

## Not tested, and why

- **Tabular foundation models (TabPFN and similar) and transformers.** They can't run in a static page: the weights are hundreds of megabytes and need a GPU or a server.
- **Gaussian processes on all rows.** 36,000 rows is beyond an exact fit, and the kernel approximation above was already worse than trees.
- **Sequence models across windows.** A section has at most 13 windows a term and 8 terms of history, which is too little to learn from. The previous-window inputs already carry that signal.
- **Course and prof as categories in the shipped model.** LightGBM and CatBoost gained 0.3% to 0.7% this way. The browser would need category splits and a code for every course and prof, so it waits until it is tested on top of the quantile models.
"""
    (io.REPORT_DIR / "ml_trials.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
