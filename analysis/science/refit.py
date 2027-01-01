"""Refit only the min and median models, keeping the rest of the production model."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor

from bossbid import features, model


def booster(options: dict, monotone=None, seed: int = 0) -> HistGradientBoostingRegressor:
    settings = dict(max_depth=4, learning_rate=0.05, max_iter=250, min_samples_leaf=25, l2_regularization=1.0, random_state=seed)
    settings.update(options.get("gbm", {}))
    if monotone is not None:
        settings["monotonic_cst"] = monotone
    return HistGradientBoostingRegressor(**settings)


def _monotone(prep: dict, options: dict):
    wanted = options.get("monotone")
    if not wanted:
        return None
    width = len(prep["columns"]) + len(prep["missing"])
    signs = [0] * width
    for name, sign in wanted.items():
        if name in prep["columns"]:
            signs[prep["columns"].index(name)] = sign
    return signs


def censored_targets(matrix: np.ndarray, target: np.ndarray, alpha: float, rounds: int = 3) -> np.ndarray:
    """Tobit by Buckley-James imputation: rows at the e$10 floor are only 'at most'."""
    floor = np.log(model.FLOOR) + 1e-9
    at_floor = target <= floor
    working = target.copy()
    for _ in range(rounds):
        weights = model._ridge(matrix, working, alpha)
        level = model._linear(weights, matrix)
        sigma = float(np.std((working - level)[~at_floor]))
        z = (floor - level[at_floor]) / sigma
        hazard = norm.pdf(z) / np.maximum(norm.cdf(z), 1e-6)
        working[at_floor] = np.minimum(level[at_floor] - sigma * hazard, floor)
    return working


def fit_family(train: pd.DataFrame, columns: list[str], options: dict) -> dict:
    spec = model.PRODUCTION
    columns = [column for column in columns if column not in options.get("drop", ())]
    train = train[train["had_bids"].astype(bool)]
    prep = model.fit_prep(train, columns)
    matrix = model.design(prep, train)
    log_median = train["log_median"].to_numpy()
    log_min = train["log_min"].to_numpy()
    gap_target = log_median - log_min
    median_target = log_median
    min_target = log_min
    if options.get("censored"):
        median_target = censored_targets(matrix, log_median, spec.ridge_alpha)
        min_target = censored_targets(matrix, log_min, spec.ridge_alpha)
        gap_target = median_target - min_target
    alpha = options.get("alpha", spec.ridge_alpha)
    fitted = {"prep": prep, "median": model._ridge(matrix, median_target, alpha)}
    if options.get("direct_min"):
        fitted["min"] = model._ridge(matrix, min_target, alpha)
    else:
        fitted["gap"] = model._ridge(matrix, gap_target, alpha)
    blend = options.get("blend", spec.price_blend)
    if blend > 0:
        monotone = _monotone(prep, options)
        bags = options.get("bags", 1)
        fitted["boost_median"] = [booster(options, monotone, seed).fit(matrix, median_target) for seed in range(bags)]
        if options.get("direct_min"):
            fitted["boost_min"] = [booster(options, monotone, seed).fit(matrix, min_target) for seed in range(bags)]
        else:
            fitted["boost_gap"] = [booster(options, None, seed).fit(matrix, gap_target) for seed in range(bags)]
    return fitted


def _boost(models: list, matrix: np.ndarray) -> np.ndarray:
    return np.mean([item.predict(matrix) for item in models], axis=0)


def predict_family(fitted: dict, rows: pd.DataFrame, options: dict) -> pd.DataFrame:
    spec = model.PRODUCTION
    matrix = model.design(fitted["prep"], rows)
    blend = options.get("blend", spec.price_blend)
    median = model._linear(fitted["median"], matrix)
    if blend > 0:
        median = (1 - blend) * median + blend * _boost(fitted["boost_median"], matrix)
    if options.get("direct_min"):
        low = model._linear(fitted["min"], matrix)
        if blend > 0:
            low = (1 - blend) * low + blend * _boost(fitted["boost_min"], matrix)
        gap = np.clip(median - low, 0.0, None)
    else:
        gap = model._linear(fitted["gap"], matrix)
        if blend > 0:
            gap = (1 - blend) * gap + blend * _boost(fitted["boost_gap"], matrix)
        gap = np.clip(gap, 0.0, None)
    is_r1 = rows["window_rank"].to_numpy() == features.R1W1_RANK
    if is_r1.any() and spec.r1_anchor_weight > 0:
        anchor = rows["log_anchor_median"].to_numpy()
        known = is_r1 & ~np.isnan(anchor)
        median = np.where(known, 0.5 * anchor + 0.5 * median, median)
    return pd.DataFrame({"mu_median": median, "mu_min": median - gap}, index=rows.index)


def ridge_level(fitted: dict, rows: pd.DataFrame, options: dict) -> pd.DataFrame:
    """Production learns spread from the ridge's own in-sample errors."""
    matrix = model.design(fitted["prep"], rows)
    median = model._linear(fitted["median"], matrix)
    if options.get("direct_min"):
        low = np.minimum(model._linear(fitted["min"], matrix), median)
    else:
        low = median - np.clip(model._linear(fitted["gap"], matrix), 0.0, None)
    return pd.DataFrame({"mu_median": median, "mu_min": low}, index=rows.index)


def spread_matrix(frame: pd.DataFrame, level: np.ndarray, columns: list[str], stats: dict | None) -> tuple[np.ndarray, dict]:
    raw = np.column_stack([frame[columns].to_numpy(float), level, frame["popular"].to_numpy(float)])
    if stats is None:
        medians = np.nanmedian(raw, axis=0)
        stats = {"medians": medians}
    raw = np.where(np.isnan(raw), stats["medians"], raw)
    if "mean" not in stats:
        stats["mean"] = raw.mean(axis=0)
        stats["std"] = raw.std(axis=0) + 1e-9
    return (raw - stats["mean"]) / stats["std"], stats


def walk(table: pd.DataFrame, base: pd.DataFrame, options: dict, first_term: int = model.FIRST_OOS_TERM) -> pd.DataFrame:
    """Walk forward, replacing the min and median columns of the baseline."""
    add_later = list(options.get("add", ()))
    add_r1 = list(options.get("add_r1", ()))
    columns = list(options.get("spread_columns", model.SPREAD_COLUMNS))
    spec = model.PRODUCTION
    output = []
    last = int(table["tidx"].max())
    for term in range(first_term, last + 1):
        rows = table[table["tidx"] == term]
        history = table[table["tidx"] < term]
        r1_train = history[(history["window_rank"] == features.R1W1_RANK) & (history["tidx"] >= 1)]
        later_train = history[history["window_rank"] > features.R1W1_RANK]
        parts = []
        for name, train, base_columns, extra in (
            ("r1", r1_train, features.R1_NUMERIC, add_r1),
            ("later", later_train, features.LATER_NUMERIC + list(spec.add), add_later),
        ):
            chosen = rows[rows["window_rank"] == features.R1W1_RANK] if name == "r1" else rows[rows["window_rank"] > features.R1W1_RANK]
            if chosen.empty:
                continue
            all_columns = base_columns + extra
            fitted = fit_family(train, all_columns, options)
            predicted = predict_family(fitted, chosen, options)
            bids = train[train["had_bids"].astype(bool)]
            fit_pred = ridge_level(fitted, bids, options)
            for target, level_name in (("median", "mu_median"), ("min", "mu_min")):
                actual = bids[f"log_{target}"].to_numpy()
                level = fit_pred[level_name].to_numpy()
                matrix, stats = spread_matrix(bids, level, columns, None)
                weights = model._ridge(matrix, np.log((actual - level) ** 2 + 1e-3), spec.spread_alpha)
                test_matrix, _ = spread_matrix(chosen, predicted[level_name].to_numpy(), columns, stats)
                predicted[f"sig_{target}"] = np.exp(0.5 * model._linear(weights, test_matrix))
            parts.append(predicted)
        output.append(rows[[]].join(pd.concat(parts)))
    new = pd.concat(output)
    result = base.copy()
    for column in ("mu_median", "mu_min", "sig_median", "sig_min"):
        result[column] = new[column].reindex(result.index)
    return result
