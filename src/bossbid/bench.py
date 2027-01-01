"""Measure every prediction against what actually happened, term by term.

Each term is predicted using earlier terms only, then compared with the real
results. The sealed term is only touched by `make final`, which runs once.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import features, io, model

EVAL_TERMS = [4, 5, 6, 7]
CURRENT = model.PRODUCTION
TARGETS = (0.80, 0.90, 0.95)
SETTINGS = np.round(np.arange(0.30, 0.995, 0.01), 2)


def term_name(tidx: int) -> str:
    """Name a term from its index, for any future term too."""
    start = 2022 + tidx // 2
    return f"{start}-{(start + 1) % 100:02d} T{1 + tidx % 2}"


TERM_NAMES = {tidx: term_name(tidx) for tidx in range(40)}
SUBSETS = {
    "All sections": lambda rows: pd.Series(True, index=rows.index),
    "Contested": lambda rows: rows["p_fill"] >= 0.5,
    "Popular": lambda rows: rows["popular"] == 1.0,
    "Popular and contested": lambda rows: (rows["popular"] == 1.0) & (rows["p_fill"] >= 0.5),
    "Round 1 Window 1": lambda rows: rows["bucket"] == "R1W1",
    "Round 1A Window 1": lambda rows: rows["bucket"] == "R1A W1",
    "Popular, Round 1A Window 1": lambda rows: (rows["bucket"] == "R1A W1") & (rows["popular"] == 1.0),
    "FNCE101": lambda rows: rows["course"] == "FNCE101",
}


def replay(table: pd.DataFrame, spec: model.Spec, terms: list[int], oos: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return scored rows with bids and ranges for the given terms."""
    oos = model.walk_forward(table, spec) if oos is None else oos
    parts = []
    for term in terms:
        rows = model.score_term(oos, term, spec)
        for setting in SETTINGS:
            rows[f"bid_{setting:.2f}"] = model.bid_for_chance(rows, float(setting))
        rows["pred_min"] = model.typical(rows, "min")
        rows["pred_median"] = model.typical(rows, "median")
        rows["pred_clear"] = model.typical(rows, "clear")
        for name in ("min", "median"):
            for coverage in (0.80, 0.95):
                low, high = model.price_range(rows, name, coverage)
                rows[f"{name}_lo_{int(coverage * 100)}"] = low
                rows[f"{name}_hi_{int(coverage * 100)}"] = high
        low, high = model.price_range(rows, "clear", 0.80)
        rows["clear_lo_80"], rows["clear_hi_80"] = low, high
        rows["won_mid"] = (rows["pred_min"] + rows["pred_median"]) / 2.0
        rows["chance_min"] = model.win_chance(rows, rows["pred_min"].to_numpy())
        rows["chance_mid"] = model.win_chance(rows, rows["won_mid"].to_numpy())
        rows["chance_median"] = model.win_chance(rows, rows["pred_median"].to_numpy())
        rows.attrs.clear()
        parts.append(rows)
    return pd.concat(parts)


def wins(rows: pd.DataFrame, bids: pd.Series | np.ndarray) -> np.ndarray:
    return np.asarray(bids) >= rows["price_needed"].to_numpy() - 1e-9


def cost_curve(rows: pd.DataFrame) -> dict:
    """Average bid needed to reach each actual win rate."""
    rates = np.array([wins(rows, rows[f"bid_{setting:.2f}"]).mean() for setting in SETTINGS])
    costs = np.array([rows[f"bid_{setting:.2f}"].mean() for setting in SETTINGS])
    result = {}
    for target in TARGETS:
        hits = np.where(rates >= target)[0]
        result[target] = float(costs[hits[0]]) if len(hits) else float("nan")
    return result


def summarise(rows: pd.DataFrame) -> dict:
    """Headline accuracy measures for one subset."""
    summary: dict = {"rows": len(rows)}
    if rows.empty:
        return summary
    summary["cost"] = cost_curve(rows)
    for key, column in (("at_min", "pred_min"), ("at_mid", "won_mid"), ("at_median", "pred_median")):
        summary[key] = (float(wins(rows, rows[column]).mean()), float(rows[column].mean()))
    summary["promised_min"] = float(rows["chance_min"].mean())
    summary["promised_mid"] = float(rows["chance_mid"].mean())
    summary["promised_median"] = float(rows["chance_median"].mean())
    for setting in (0.80, 0.90, 0.95):
        column = f"bid_{setting:.2f}"
        summary[f"rated_{int(setting * 100)}"] = (float(wins(rows, rows[column]).mean()), float(rows[column].mean()))
    bids = rows[rows["had_bids"].astype(bool)]
    for name, actual in (("min", "min_bid"), ("median", "median_bid")):
        if bids.empty:
            continue
        truth = bids[actual].to_numpy()
        guess = bids[f"pred_{name}"].to_numpy()
        for coverage in (80, 95):
            low = bids[f"{name}_lo_{coverage}"].to_numpy()
            high = bids[f"{name}_hi_{coverage}"].to_numpy()
            inside = (truth >= low - 1e-9) & (truth <= high + 1e-9)
            summary[f"{name}_cover_{coverage}"] = float(inside.mean())
            summary[f"{name}_width_{coverage}"] = (float(low.mean()), float(high.mean()))
        summary[f"{name}_within_5pct"] = float((np.abs(guess / truth - 1.0) <= 0.05).mean())
        summary[f"{name}_within_10"] = float((np.abs(guess - truth) <= 10.0).mean())
        summary[f"{name}_within_5"] = float((np.abs(guess - truth) <= 5.0).mean())
        summary[f"{name}_within_20pct"] = float((np.abs(guess / truth - 1.0) <= 0.20).mean())
        summary[f"{name}_typical_miss"] = float(np.median(np.abs(guess - truth)))
        summary[f"{name}_miss_95"] = float(np.quantile(np.abs(guess - truth), 0.95))
        summary["bid_rows"] = len(bids)
    if rows["filled"].nunique() == 2:
        summary["fill_auc"] = float(roc_auc_score(rows["filled"], rows["p_fill"]))
    return summary


def log_loss_fill(rows: pd.DataFrame) -> float:
    fill = np.clip(rows["p_fill"].to_numpy(), 1e-6, 1 - 1e-6)
    actual = rows["filled"].to_numpy()
    return float(-(actual * np.log(fill) + (1 - actual) * np.log(1 - fill)).mean())


def calibration_gap(rows: pd.DataFrame) -> float:
    """Average gap in points between promised and actual wins across settings."""
    gaps = []
    for setting in (0.50, 0.60, 0.70, 0.80, 0.90, 0.95):
        chosen = rows[rows[f"bid_{setting:.2f}"] > model.FLOOR]
        if len(chosen):
            gaps.append(abs(wins(chosen, chosen[f"bid_{setting:.2f}"]).mean() - setting))
    return float(np.mean(gaps) * 100.0)


def experiment_row(name: str, table: pd.DataFrame, spec: model.Spec) -> dict:
    """Score one configuration on the same terms as every other."""
    rows = replay(table, spec, EVAL_TERMS)
    contested = rows[rows["p_fill"] >= 0.5]
    cost_all = cost_curve(rows)
    cost_contested = cost_curve(contested)
    popular_first = rows[(rows["bucket"] == "R1A W1") & (rows["popular"] == 1.0)]
    cost_popular = cost_curve(popular_first)
    filled = rows[rows["filled"] == 1.0]
    return {
        "Change": name,
        "Cost 90% all": round(cost_all[0.90], 2),
        "Cost 90% contested": round(cost_contested[0.90], 2),
        "Cost 90% popular 1A W1": round(cost_popular[0.90], 2),
        "Fill log-loss": round(log_loss_fill(rows), 4),
        "Clearing error": round(float(np.sqrt(((filled["log_clearing"] - filled["mu_clear"]) ** 2).mean())), 4),
        "Promise gap": round(calibration_gap(rows), 2),
    }


def experiments(frame: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Test each idea against the base configuration."""
    base = model.Spec()
    eligibility = ("core_module", "core_before_open")
    runs = [
        ("Chosen model (December 2026)", table, CURRENT),
        ("Chosen model with the logistic fill chance only", table, model.with_spec(CURRENT, fill_trees=0.0)),
        ("Chosen model with tree fill chance only", table, model.with_spec(CURRENT, fill_trees=1.0)),
        ("November 2026 model", table, model.with_spec(CURRENT, fill_trees=0.0, quantile_prices=False)),
        ("Base model", table, base),
        ("Seats after the window (not visible to students)", features.build_features(frame, use_processed_seats=True), base),
        ("Without eligibility features", table, model.with_spec(base, drop=eligibility)),
        ("Without min-median gap history", table, model.with_spec(base, drop=("h_gap", "anchor_gap"))),
        ("Without seat-by-round terms", table, model.with_spec(base, drop=("few_seats", "one_seat_r2", "two_seats_r2"))),
        ("Without live course signals", table, model.with_spec(base, drop=("log_course_open", "log_prof_other_open", "seat_share"))),
        ("Without linear trend", table, model.with_spec(base, drop=("tidx",))),
        ("Without fill recalibration", table, model.with_spec(base, recalibrate_fill=False)),
        ("Flat spread", table, model.with_spec(base, spread=False)),
        ("Frozen calibration (never re-learns)", table, model.with_spec(base, frozen_calibration=True)),
        ("Weaker ridge (alpha 30)", table, model.with_spec(base, ridge_alpha=30.0)),
        ("Stronger ridge (alpha 1000)", table, model.with_spec(base, ridge_alpha=1000.0)),
        ("Course corrections (k=15)", table, model.with_spec(base, course_shrink=15.0)),
        ("Machine learning blend (50% boosted trees)", table, model.with_spec(base, gbm_blend=0.5)),
        ("Machine learning blend plus ridge 1000", table, model.with_spec(base, gbm_blend=0.5, ridge_alpha=1000.0)),
        ("Adding Exchange results for Round 2", table, model.with_spec(base, add=("exchange_log_top", "exchange_bid"))),
        ("Adding remaining demand", table, model.with_spec(base, add=("pool_left_share",))),
        ("Adding prof history across courses", table, model.with_spec(base, add=("h_prof_log_clearing",))),
        ("Adding leftover record and last Round 1 price with results entered", table, model.with_spec(CURRENT, add=CURRENT.add + CURRENT.blind_add)),
        ("Last 4 terms of training only", table, model.with_spec(base, train_terms=4)),
    ]
    results = []
    for name, data, spec in runs:
        started = time.time()
        results.append(experiment_row(name, data, spec))
        print(f"  {name}: {time.time() - started:.0f}s", flush=True)
    return pd.DataFrame(results)


def learning_curve(table: pd.DataFrame) -> pd.DataFrame:
    """Measure how accuracy changes with more terms of history, over three test terms."""
    results = []
    for terms in (1, 2, 3, 4, 5):
        errors, aucs = [], []
        spec = model.with_spec(CURRENT, train_terms=terms)
        for term in (5, 6, 7):
            fitted = model.fit(table[table["tidx"] < term], spec)
            rows = table[table["tidx"] == term]
            predicted = rows.join(model.predict(fitted, rows, spec))
            filled = predicted[predicted["filled"] == 1.0]
            errors.append(float(np.sqrt(((filled["log_clearing"] - filled["mu_clear"]) ** 2).mean())))
            aucs.append(float(roc_auc_score(predicted["filled"], predicted["fill_raw"])))
        results.append(
            {
                "Terms of training data": terms,
                "Clearing price error": round(float(np.mean(errors)), 4),
                "Fill AUC": round(float(np.mean(aucs)), 3),
            }
        )
    return pd.DataFrame(results)


def open_problem(rows: pd.DataFrame) -> pd.DataFrame:
    """Check the known weakness: leftover seats at popular big-course profs."""
    early = rows["window_rank"].isin([21, 22, 23, 31])
    many_seats = rows["open_seats"] >= 5
    big = rows["n_sections"].fillna(1) >= 5
    slices = {
        "FNCE101, early windows, 5+ seats": (rows["course"] == "FNCE101") & early & many_seats,
        "Popular, big courses, early windows, 5+ seats": (rows["popular"] == 1.0) & big & early & many_seats,
        "Popular, big courses, early windows, any seats": (rows["popular"] == 1.0) & big & early,
    }
    results = []
    for name, mask in slices.items():
        chosen = rows[mask]
        if len(chosen):
            results.append(
                {
                    "Slice": name,
                    "Rows": len(chosen),
                    "Predicted fill": f"{chosen['p_fill'].mean():.0%}",
                    "Actual fill": f"{chosen['filled'].mean():.0%}",
                    "Rated 90% won": f"{wins(chosen, chosen['bid_0.90']).mean():.0%}",
                    "Average bid": _money(float(chosen["bid_0.90"].mean())),
                }
            )
    return pd.DataFrame(results)


def miss_slices(rows: pd.DataFrame) -> pd.DataFrame:
    """Find where a term's predictions were furthest off."""
    rows = rows.copy()
    rows["seat_band"] = np.select([rows["open_seats"] == 1, rows["open_seats"] <= 7], ["1 seat", "2-7 seats"], default="8+ seats")
    rows["type"] = np.where(rows["popular"] == 1.0, "Popular", "Ordinary")
    rows["size"] = np.where(rows["n_sections"].fillna(1) >= 5, "Large course", "Small course")
    filled = rows[rows["filled"] == 1.0].copy()
    filled["error"] = filled["log_clearing"] - filled["mu_clear"]
    results = []
    for column in ("bucket", "type", "seat_band", "size"):
        for value, group in filled.groupby(column):
            if len(group) < 30:
                continue
            everything = rows[rows[column] == value]
            results.append(
                {
                    "Slice": value,
                    "Rows": len(group),
                    "Clearing vs prediction": float(np.exp(group["error"].mean()) - 1.0),
                    "Predicted fill": float(everything["p_fill"].mean()),
                    "Actual fill": float(everything["filled"].mean()),
                }
            )
    return pd.DataFrame(results)


def _pct(value: float, places: int = 0) -> str:
    return "n/a" if value != value else f"{value:.{places}%}"


def _money(value: float) -> str:
    return "n/a" if value != value else f"e${value:.2f}"


def _pair(values: tuple[float, float]) -> str:
    return f"{values[0]:.0%} / e${values[1]:.2f}"


def _table(frame: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(str(column) for column in frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(str(value) for value in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def price_accuracy_table(summary: dict) -> pd.DataFrame:
    """How close the predicted min and median came, by window and section type."""
    groups = [("All windows", summary["subsets"]["All sections"])]
    groups += [(name, summary["windows"][name]) for name in model.BUCKETS if summary["windows"][name].get("bid_rows")]
    groups += [("Popular sections", summary["subsets"]["Popular"]), ("Likely to fill up", summary["subsets"]["Contested"])]
    lines = []
    for name, entry in groups:
        for kind, label in (("min", "Min"), ("median", "Median")):
            lines.append(
                {
                    "Group": name,
                    "Price": label,
                    "Typical miss": _money(entry[f"{kind}_typical_miss"]),
                    "Within e$5": _pct(entry[f"{kind}_within_5"]),
                    "Within e$10": _pct(entry[f"{kind}_within_10"]),
                    "Within 5%": _pct(entry[f"{kind}_within_5pct"]),
                    "Within 20%": _pct(entry[f"{kind}_within_20pct"]),
                    "Allowance for 95% of cases": _money(entry[f"{kind}_miss_95"]),
                }
            )
    return pd.DataFrame(lines)


def accuracy_tables(rows: pd.DataFrame) -> dict:
    """Build all summary numbers, kept as data for reports and the app."""
    result = {"subsets": {}, "windows": {}, "terms": {}, "contested_windows": {}}
    for name, picker in SUBSETS.items():
        result["subsets"][name] = summarise(rows[picker(rows)])
    for bucket in model.BUCKETS:
        chosen = rows[rows["bucket"] == bucket]
        result["windows"][bucket] = summarise(chosen)
        result["contested_windows"][bucket] = summarise(chosen[chosen["p_fill"] >= 0.5])
    for term, group in rows.groupby("tidx"):
        entry = summarise(group)
        entry["contested"] = summarise(group[group["p_fill"] >= 0.5])
        result["terms"][TERM_NAMES[int(term)]] = entry
    return result


def entry_table(summary: dict) -> pd.DataFrame:
    """Later windows with this term's results entered, and without them."""
    lines = []
    groups = [("Entered", summary["later"]), ("Not entered", summary["blind"])]
    groups += [("Entered, likely to fill up", summary["later_contested"]), ("Not entered, likely to fill up", summary["blind_contested"])]
    for name, entry in groups:
        for kind, label in (("min", "Min"), ("median", "Median")):
            lines.append(
                {
                    "This term's results": name,
                    "Price": label,
                    "Typical miss": _money(entry[f"{kind}_typical_miss"]),
                    "80% range held": _pct(entry[f"{kind}_cover_80"], 1),
                    "Typical 80% range": f"e${entry[f'{kind}_width_80'][0]:.0f}–{entry[f'{kind}_width_80'][1]:.0f}",
                    "95% range held": _pct(entry[f"{kind}_cover_95"], 1),
                }
            )
    return pd.DataFrame(lines)


def add_entry_summary(summary: dict, rows: pd.DataFrame, blind: pd.DataFrame) -> dict:
    """Add the entered and not-entered comparison to a summary."""
    later = rows[rows["window_rank"] > features.R1W1_RANK]
    summary["later"] = summarise(later)
    summary["later_contested"] = summarise(later[later["p_fill"] >= 0.5])
    summary["blind"] = summarise(blind)
    summary["blind_contested"] = summarise(blind[blind["p_fill"] >= 0.5])
    return summary


def write_benchmarks(summary: dict, experiment_frame: pd.DataFrame, curve: pd.DataFrame, problem: pd.DataFrame, problem_blind: pd.DataFrame) -> None:
    """Write the main benchmark report."""
    subset_lines = []
    for name, entry in summary["subsets"].items():
        subset_lines.append(
            {
                "Subset": name,
                "Rows": f"{entry['rows']:,}",
                "At predicted min": _pair(entry["at_min"]),
                "Halfway": _pair(entry["at_mid"]),
                "At predicted median": _pair(entry["at_median"]),
                "Rated 80%": _pair(entry["rated_80"]),
                "Rated 90%": _pair(entry["rated_90"]),
                "Rated 95%": _pair(entry["rated_95"]),
            }
        )
    window_lines = []
    for bucket, entry in summary["contested_windows"].items():
        if entry["rows"] == 0:
            continue
        window_lines.append(
            {
                "Window": bucket,
                "Rows": f"{entry['rows']:,}",
                "At predicted min": _pair(entry["at_min"]),
                "At predicted median": _pair(entry["at_median"]),
                "Rated 90%": _pair(entry["rated_90"]),
                "Rated 95%": _pair(entry["rated_95"]),
            }
        )
    range_lines = []
    for name in ("All sections", "Contested", "Popular"):
        entry = summary["subsets"][name]
        for kind, label in (("min", "Min"), ("median", "Median")):
            range_lines.append(
                {
                    "Subset": name,
                    "Price": label,
                    "80% range held": _pct(entry[f"{kind}_cover_80"], 1),
                    "Typical 80% range": f"e${entry[f'{kind}_width_80'][0]:.0f}–{entry[f'{kind}_width_80'][1]:.0f}",
                    "95% range held": _pct(entry[f"{kind}_cover_95"], 1),
                    "Typical 95% range": f"e${entry[f'{kind}_width_95'][0]:.0f}–{entry[f'{kind}_width_95'][1]:.0f}",
                    "Within 5%": _pct(entry[f"{kind}_within_5pct"]),
                    "Within e$10": _pct(entry[f"{kind}_within_10"]),
                    "Typical miss": _money(entry[f"{kind}_typical_miss"]),
                }
            )
    cost_lines = [
        {
            "Subset": name,
            "80% wins": _money(entry["cost"][0.80]),
            "90% wins": _money(entry["cost"][0.90]),
            "95% wins": _money(entry["cost"][0.95]),
        }
        for name, entry in summary["subsets"].items()
    ]
    term_lines = []
    for term, entry in summary["terms"].items():
        contested = entry["contested"]
        term_lines.append(
            {
                "Term": term,
                "Rated 90%, all": _pair(entry["rated_90"]),
                "Rated 95%, all": _pair(entry["rated_95"]),
                "Rated 95%, contested": _pair(contested["rated_95"]),
                "Min 95% range held": _pct(entry["min_cover_95"], 1),
                "Median 95% range held": _pct(entry["median_cover_95"], 1),
                "Fill AUC": f"{entry['fill_auc']:.3f}",
            }
        )
    text = f"""# Benchmarks

Generated by `make bench`. Do not edit by hand.

Every figure compares predictions with what actually happened. Each term was predicted using earlier terms only, on {EVAL_TERMS and TERM_NAMES[EVAL_TERMS[0]]} to {TERM_NAMES[EVAL_TERMS[-1]]}. Seats use what a student can see when the window opens. The sealed term is not included.

"Contested" means the model rated the section at least 50% likely to fill. Each cell shows the win rate and the average bid.

## How close the predicted min and median came

Only windows that received bids have a min and median. The last column is how far either side of the prediction you'd have to allow to cover 95% of real results.

{_table(price_accuracy_table(summary))}

## Win rate at each bid

{_table(pd.DataFrame(subset_lines))}

## Contested sections by window

{_table(pd.DataFrame(window_lines))}

## Cost to reach a real win rate

{_table(pd.DataFrame(cost_lines))}

## Ranges and price accuracy

{_table(pd.DataFrame(range_lines))}

## When this term's results aren't entered

Windows after Round 1 Window 1 rest on that section's earlier results from the same term. When a student hasn't entered them, the app uses a separate model that leaves them out, so these ranges are wider and honest about it.

{_table(entry_table(summary))}

## Stability by term

{_table(pd.DataFrame(term_lines))}

## The brief's known problem

Does the model overrate the chance that leftover seats at popular profs in big courses go unfilled?

With this term's results entered:

{_table(problem)}

Without them:

{_table(problem_blind)}

## Experiments

Lower is better in every column. Cost is the average bid needed for 90% real wins. Clearing error is log error. Promise gap is the average distance in points between the stated chance and real wins, for bids above e$10.

{_table(experiment_frame)}

## Does more data help?

Average across 2024-25 T2, 2025-26 T1 and 2025-26 T2, each predicted from its latest 1 to 5 terms of history.

{_table(curve)}
"""
    for name in ("ml_trials.md", "method_trials.md"):
        trials = io.REPORT_DIR / name
        if trials.exists():
            text += "\n" + trials.read_text().replace("# ", "## ", 1)
    (io.REPORT_DIR / "benchmarks.md").write_text(text)


def write_walk_forward(rows: pd.DataFrame, frozen: pd.DataFrame) -> None:
    """Log what the model predicted and what happened, term by term."""
    sections = []
    for term, group in rows.groupby("tidx"):
        name = TERM_NAMES[int(term)]
        filled = group[group["filled"] == 1.0]
        drift = float(np.exp((filled["log_clearing"] - filled["mu_clear"]).mean()) - 1.0)
        rated = wins(group, group["bid_0.90"]).mean()
        frozen_group = frozen[frozen["tidx"] == term]
        frozen_rate = wins(frozen_group, frozen_group["bid_0.90"]).mean()
        slices = miss_slices(group)
        slices["gap"] = slices["Clearing vs prediction"].abs()
        worst = slices.sort_values("gap", ascending=False).head(4)
        lines = []
        for row in worst.itertuples(index=False):
            lines.append(
                {
                    "Slice": row.Slice,
                    "Rows": row.Rows,
                    "Clearing vs prediction": f"{row[2]:+.0%}",
                    "Predicted fill": f"{row[3]:.0%}",
                    "Actual fill": f"{row[4]:.0%}",
                }
            )
        direction = "above" if drift > 0 else "below"
        sections.append(
            f"""## {name}

- **Predicted:** {group["p_fill"].mean():.0%} of sections would fill, at a typical clearing price of {_money(float(np.exp(filled["mu_clear"].median())))}.
- **Happened:** {group["filled"].mean():.0%} filled, at a typical clearing price of {_money(float(filled["price_needed"].median()))}. Prices ran {abs(drift):.0%} {direction} prediction.
- **"90%" bid:** won {rated:.0%}. The model that stopped learning won {frozen_rate:.0%}.

Biggest misses:

{_table(pd.DataFrame(lines))}
"""
        )
    contested = rows[rows["p_fill"] >= 0.5]
    frozen_contested = frozen[frozen["p_fill"] >= 0.5]
    text = f"""# Walk-forward log

Generated by `make bench`. Do not edit by hand.

Each term below was predicted using only earlier terms, then compared with what happened. The model refits and re-learns its calibration automatically every term.

The comparison model stopped learning after {TERM_NAMES[3]}: it keeps that model and calibration, and only sees new history lookups.

| Measure | Keeps learning | Stopped learning |
|---|---|---|
| Promise gap, points | {calibration_gap(rows):.2f} | {calibration_gap(frozen):.2f} |
| Fill log-loss | {log_loss_fill(rows):.4f} | {log_loss_fill(frozen):.4f} |
| Cost of 90% real wins, all sections | {_money(cost_curve(rows)[0.90])} | {_money(cost_curve(frozen)[0.90])} |
| Cost of 90% real wins, contested | {_money(cost_curve(contested)[0.90])} | {_money(cost_curve(frozen_contested)[0.90])} |

{chr(10).join(sections)}"""
    (io.REPORT_DIR / "walk_forward.md").write_text(text)


def run() -> None:
    """Run all benchmarks on development terms."""
    frame = io.load_dev()
    table = features.build_features(frame)
    spec = CURRENT
    print("replaying past terms", flush=True)
    rows = replay(table, spec, EVAL_TERMS)
    frozen = replay(table, model.with_spec(spec, frozen_calibration=True, freeze_at=4), EVAL_TERMS)
    blind = replay(table, spec, EVAL_TERMS, model.walk_forward_blind(table, spec))
    print("running experiments", flush=True)
    experiment_frame = experiments(frame, table)
    curve = learning_curve(table)
    summary = add_entry_summary(accuracy_tables(rows), rows, blind)
    write_benchmarks(summary, experiment_frame, curve, open_problem(rows), open_problem(blind))
    write_walk_forward(rows, frozen)
    (io.REPORT_DIR / "benchmarks.json").write_text(json.dumps(summary, indent=4, default=_json_default))
    print(experiment_frame.to_string(index=False), flush=True)
    print(curve.to_string(index=False), flush=True)


def _json_default(value):
    return float(value)


def latest() -> None:
    """Score the newest term after its export is added: `make update`."""
    frame = io.load_all()
    table = features.build_features(frame)
    term = int(table["tidx"].max())
    rows = replay(table, CURRENT, [term])
    entry = summarise(rows)
    contested = summarise(rows[rows["p_fill"] >= 0.5])
    lines = pd.DataFrame(
        [
            {
                "Sections": name,
                "Rows": f"{item['rows']:,}",
                "Rated 80%": _pair(item["rated_80"]),
                "Rated 90%": _pair(item["rated_90"]),
                "Rated 95%": _pair(item["rated_95"]),
                "Min 95% range held": _pct(item["min_cover_95"], 1),
                "Median 95% range held": _pct(item["median_cover_95"], 1),
            }
            for name, item in (("All", entry), ("Contested", contested))
        ]
    )
    (io.REPORT_DIR / "latest_term.md").write_text(
        f"""# Latest term check

Generated by `make update`. {term_name(term)} was predicted using earlier terms only, then compared with what happened.

{_table(lines)}
"""
    )
    print((io.REPORT_DIR / "latest_term.md").read_text())


def final(rescore: bool = False) -> None:
    """Score the sealed term with the frozen configuration.

    It was first scored once on 2026-11-01. `rescore` reports a later model
    change that was chosen on development terms only, and labels it as such.
    """
    marker = io.REPORT_DIR / "sealed_result.md"
    if marker.exists() and not rescore:
        raise SystemExit("The sealed term has already been scored. It can only be used once.")
    sealed = io.load_sealed(confirm_final_score=True)
    frame = pd.concat([io.load_dev(), sealed], ignore_index=True)
    table = features.build_features(frame)
    rows = replay(table, CURRENT, [8])
    blind = replay(table, CURRENT, [8], model.walk_forward_blind(table, CURRENT))
    summary = add_entry_summary(accuracy_tables(rows), rows, blind)
    (io.REPORT_DIR / "sealed_result.json").write_text(json.dumps(summary, indent=4, default=_json_default))
    lines = []
    for name, entry in summary["subsets"].items():
        if entry["rows"] == 0:
            continue
        lines.append(
            {
                "Subset": name,
                "Rows": f"{entry['rows']:,}",
                "At predicted min": _pair(entry["at_min"]),
                "At predicted median": _pair(entry["at_median"]),
                "Rated 90%": _pair(entry["rated_90"]),
                "Rated 95%": _pair(entry["rated_95"]),
                "Min 95% range held": _pct(entry.get("min_cover_95", float("nan")), 1),
                "Median 95% range held": _pct(entry.get("median_cover_95", float("nan")), 1),
            }
        )
    note = (
        f"First scored once on {io.SEALED_TERM}. Rescored after the November 2026 method trials and the December 2026 machine-learning trials, all chosen on development terms only."
        if rescore
        else f"Scored once on {io.SEALED_TERM}, which played no part in choosing the model."
    )
    marker.write_text(
        f"""# Sealed test result

{note} Generated by `make final`.

{_table(pd.DataFrame(lines))}

## How close the predicted min and median came

{_table(price_accuracy_table(summary))}

## When this term's results aren't entered

{_table(entry_table(summary))}
"""
    )
    print(marker.read_text())


if __name__ == "__main__":
    if "--final" in sys.argv:
        final(rescore="--rescore" in sys.argv)
    elif "--latest" in sys.argv:
        latest()
    else:
        run()
