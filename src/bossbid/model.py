"""The bid model: chance a section fills, clearing price, published min and median.

Three families. Round 1 Window 1 uses history only. Later windows use that
section's earlier results from the same term when a student has entered them,
and a separate family predicts without them, so last year's numbers never pose
as this term's. Everything fitted here is plain numbers, so `web/` can reproduce
each prediction exactly.

Bids are set on the clearing price. Published Min and Median Bid are predicted
separately for display, because a published min from a section with seats left
isn't a price anyone had to pay.

The min and median come from quantile models: one boosted model per level of the
price's distribution, so each section gets its own range and shape. Earlier
terms' outcomes then correct the levels (`fit_calibration`). The chance a section
fills averages a logistic model with boosted trees. `reports/ml_trials.md` has
the tests behind both.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from . import features

FLOOR = 10.0
LEVELS = np.linspace(0.0, 1.0, 201)
MIN_POOL = 30
RANGE_STEPS = 41
MIDDLE_LEVEL = 100
BAND_LOWEST = 0.03
# Normal-distribution widths of the 10-90 and 2.5-97.5 bands, so both read as one spread.
BANDS = ((0.10, 0.90, 2.563), (0.025, 0.975, 3.92))
FIRST_OOS_TERM = 2
SPREAD_COLUMNS = ["log_seats", "one_seat", "seat_le3"]
# Levels of the min and median distributions that get their own model. The ends
# are the edges of the 95% range; the curve between levels is a straight line.
QUANTILE_LEVELS = (0.025, 0.1, 0.3, 0.5, 0.7, 0.9, 0.975)
KNOT_LEVELS = np.array((0.0,) + QUANTILE_LEVELS + (1.0,))
TAIL_STRETCH = 2.0
LIKELY_RANGE = 0.80
PRICES = ("median", "min")
BUCKETS = ["R1W1", "R1W2", "R1A W1", "R1A W2", "R1A W3", "R1B", "R2", "R2A"]


def bucket_of(rank: pd.Series) -> pd.Series:
    """Group window ranks into the windows students choose between."""
    mapping = {11: "R1W1", 12: "R1W2", 21: "R1A W1", 22: "R1A W2", 23: "R1A W3", 31: "R1B", 32: "R1B"}
    mapping.update({61: "R2", 62: "R2", 63: "R2", 71: "R2A", 72: "R2A", 73: "R2A"})
    return rank.map(mapping)


@dataclass(frozen=True)
class Spec:
    """Every tunable setting, so experiments are one line each."""

    ridge_alpha: float = 300.0
    fill_c: float = 0.05
    spread_alpha: float = 10.0
    drop: tuple[str, ...] = ()
    spread: bool = True
    recalibrate_fill: bool = True
    r1_anchor_weight: float = 0.5
    train_terms: int | None = None
    gbm_blend: float = 0.0
    frozen_calibration: bool = False
    course_shrink: float = 0.0
    add: tuple[str, ...] = ()
    blind_add: tuple[str, ...] = ()
    freeze_at: int | None = None
    price_blend: float = 0.0
    shortest_range: bool = False
    deep_prices: bool = False
    quantile_width: bool = False
    middle_min: bool = False
    quantile_prices: bool = False
    fill_trees: float = 0.0


# Chosen on development terms only: see reports/benchmarks.md.
PRODUCTION = Spec(
    gbm_blend=0.5,
    price_blend=0.7,
    add=("h_prof_log_clearing",),
    blind_add=tuple(features.BLIND_EXTRA),
    shortest_range=True,
    deep_prices=True,
    quantile_width=True,
    middle_min=True,
    quantile_prices=True,
    fill_trees=0.5,
)


def fit_prep(frame: pd.DataFrame, columns: list[str]) -> dict:
    """Learn imputation and scaling. Blank values get their own indicator."""
    values = frame[columns].to_numpy(dtype=float)
    medians = frame[columns].astype(float).median().fillna(0.0).to_numpy()
    missing = [index for index in range(len(columns)) if np.isnan(values[:, index]).any()]
    prep = {"columns": list(columns), "medians": medians, "missing": missing, "mean": None, "std": None}
    raw = _raw_design(prep, frame)
    scaler = StandardScaler().fit(raw)
    prep["mean"] = scaler.mean_
    prep["std"] = scaler.scale_
    return prep


def _raw_design(prep: dict, frame: pd.DataFrame) -> np.ndarray:
    values = frame[prep["columns"]].to_numpy(dtype=float)
    blank = np.isnan(values)
    filled = np.where(blank, prep["medians"], values)
    return np.hstack([filled, blank[:, prep["missing"]].astype(float)])


def design(prep: dict, frame: pd.DataFrame) -> np.ndarray:
    """Apply a fitted preparation to new rows."""
    return (_raw_design(prep, frame) - prep["mean"]) / prep["std"]


def _ridge(matrix: np.ndarray, target: np.ndarray, alpha: float) -> dict:
    fitted = Ridge(alpha=alpha).fit(matrix, target)
    return {"intercept": float(fitted.intercept_), "coef": fitted.coef_.copy()}


def _linear(weights: dict, matrix: np.ndarray) -> np.ndarray:
    return weights["intercept"] + matrix @ weights["coef"]


def _spread_matrix(frame: pd.DataFrame, level: np.ndarray) -> np.ndarray:
    return np.column_stack([frame[SPREAD_COLUMNS].to_numpy(float), level, frame["popular"].to_numpy(float)])


def _fit_spread(frame: pd.DataFrame, level: np.ndarray, residual: np.ndarray, alpha: float) -> dict:
    matrix = _spread_matrix(frame, level)
    scaler = StandardScaler().fit(matrix)
    weights = _ridge(scaler.transform(matrix), np.log(residual**2 + 1e-3), alpha)
    return {"mean": scaler.mean_, "std": scaler.scale_, "weights": weights}


def _apply_spread(spread: dict | None, frame: pd.DataFrame, level: np.ndarray) -> np.ndarray:
    if spread is None:
        return np.ones(len(frame))
    matrix = (_spread_matrix(frame, level) - spread["mean"]) / spread["std"]
    return np.exp(0.5 * _linear(spread["weights"], matrix))


def stage_of(rank: pd.Series) -> pd.Series:
    """Pool fill models by stage: R1W1, the rest of Round 1, and Round 2."""
    return pd.Series(np.select([rank == 11, rank < 60], ["r1w1", "round1"], default="round2"), index=rank.index)


def _booster() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_depth=4, learning_rate=0.05, max_iter=250, min_samples_leaf=25, l2_regularization=1.0, random_state=0
    )


def _price_booster(spec: Spec) -> HistGradientBoostingRegressor:
    """Boosted trees for the min and median."""
    if not spec.deep_prices:
        return _booster()
    return HistGradientBoostingRegressor(
        max_depth=5, learning_rate=0.03, max_iter=400, min_samples_leaf=40, l2_regularization=1.0, random_state=0
    )


def _quantile_booster(level: float) -> HistGradientBoostingRegressor:
    """Small quantile model. Smaller ones lost under 0.2%: see reports/method_trials.md."""
    return HistGradientBoostingRegressor(
        loss="quantile",
        quantile=level,
        max_depth=3,
        learning_rate=0.08,
        max_iter=120,
        min_samples_leaf=60,
        l2_regularization=1.0,
        random_state=0,
    )


def _fill_booster() -> HistGradientBoostingClassifier:
    """Boosted trees for the chance a section fills."""
    return HistGradientBoostingClassifier(
        max_depth=5, learning_rate=0.03, max_iter=400, min_samples_leaf=40, l2_regularization=1.0, random_state=0
    )


def _level_booster(level: float) -> LGBMRegressor:
    """One level of a price's distribution.

    LightGBM resets each leaf to the exact quantile of its rows, which matters
    here because a fifth of published mins sit exactly on the e$10 floor.
    """
    return LGBMRegressor(
        objective="quantile",
        alpha=level,
        n_estimators=200,
        learning_rate=0.06,
        num_leaves=16,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_lambda=5.0,
        random_state=0,
        deterministic=True,
        force_row_wise=True,
        n_jobs=4,
        verbose=-1,
    )


def _fit_levels(matrix: np.ndarray, target: np.ndarray) -> list:
    return [_level_booster(level).fit(matrix, target) for level in QUANTILE_LEVELS]


def _apply_levels(boosters: list, matrix: np.ndarray) -> np.ndarray:
    """Predict every level, sorted so a higher level is never a lower price."""
    return np.sort(np.column_stack([booster.predict(matrix) for booster in boosters]), axis=1)


def level_columns(name: str) -> list[str]:
    return [f"q_{name}_{index}" for index in range(len(QUANTILE_LEVELS))]


def has_levels(rows: pd.DataFrame) -> bool:
    return "q_median_0" in rows.columns


def _fit_bands(matrix: np.ndarray, target: np.ndarray) -> list:
    """Fit the four quantile models that set one price's width."""
    return [
        (_quantile_booster(low).fit(matrix, target), _quantile_booster(high).fit(matrix, target), scale)
        for low, high, scale in BANDS
    ]


def _apply_bands(bands: list, matrix: np.ndarray) -> np.ndarray:
    """Average the bands' widths into one spread for each section."""
    widths = [np.maximum((high.predict(matrix) - low.predict(matrix)) / scale, BAND_LOWEST) for low, high, scale in bands]
    return np.mean(widths, axis=0)


def _fit_course_shifts(rows: pd.DataFrame, residual: np.ndarray, strength: float) -> dict:
    """Shrink each course's average error towards zero."""
    grouped = pd.DataFrame({"course": rows["course"].to_numpy(), "residual": residual}).groupby("course")["residual"]
    shifts = grouped.sum() / (grouped.size() + strength)
    return shifts.to_dict()


def fit_family(train: pd.DataFrame, columns: list[str], spec: Spec) -> dict:
    """Fit one family's fill, clearing, median and gap models."""
    columns = [column for column in columns if column not in spec.drop]
    prep = fit_prep(train, columns)
    matrix = design(prep, train)
    filled = train["filled"].to_numpy() == 1.0
    has_bids = train["had_bids"].to_numpy().astype(bool)
    model: dict = {"prep": prep, "fill": {}}

    stages = stage_of(train["window_rank"])
    for stage in stages.unique():
        mask = (stages == stage).to_numpy()
        fitted = LogisticRegression(C=spec.fill_c, max_iter=3000).fit(matrix[mask], train["filled"].to_numpy()[mask])
        model["fill"][stage] = {"intercept": float(fitted.intercept_[0]), "coef": fitted.coef_[0].copy()}

    if spec.fill_trees > 0:
        model["fill_trees"] = _fill_booster().fit(matrix, train["filled"].to_numpy().astype(int))

    log_clearing = train["log_clearing"].to_numpy()
    model["clearing"] = _ridge(matrix[filled], log_clearing[filled], spec.ridge_alpha)
    level = _linear(model["clearing"], matrix[filled])
    residual = log_clearing[filled] - level
    model["clearing_spread"] = (
        _fit_spread(train[filled], level, residual, spec.spread_alpha) if spec.spread else None
    )
    if spec.course_shrink > 0:
        model["course_shifts"] = _fit_course_shifts(train[filled], residual, spec.course_shrink)
    if spec.gbm_blend > 0:
        model["booster"] = _booster().fit(matrix[filled], log_clearing[filled])

    log_median = train["log_median"].to_numpy()
    log_min = train["log_min"].to_numpy()
    if spec.quantile_prices:
        model["levels"] = {"median": _fit_levels(matrix[has_bids], log_median[has_bids]), "min": _fit_levels(matrix[has_bids], log_min[has_bids])}
        return model
    model["median"] = _ridge(matrix[has_bids], log_median[has_bids], spec.ridge_alpha)
    model["gap"] = _ridge(matrix[has_bids], (log_median - log_min)[has_bids], spec.ridge_alpha)
    if spec.price_blend > 0:
        model["booster_median"] = _price_booster(spec).fit(matrix[has_bids], log_median[has_bids])
        model["booster_gap"] = _price_booster(spec).fit(matrix[has_bids], (log_median - log_min)[has_bids])
    if spec.quantile_width:
        model["bands_median"] = _fit_bands(matrix[has_bids], log_median[has_bids])
        model["bands_min"] = _fit_bands(matrix[has_bids], log_min[has_bids])
        return model
    median_level = _linear(model["median"], matrix[has_bids])
    min_level = median_level - np.clip(_linear(model["gap"], matrix[has_bids]), 0.0, None)
    model["median_spread"] = (
        _fit_spread(train[has_bids], median_level, log_median[has_bids] - median_level, spec.spread_alpha)
        if spec.spread
        else None
    )
    model["min_spread"] = (
        _fit_spread(train[has_bids], min_level, log_min[has_bids] - min_level, spec.spread_alpha)
        if spec.spread
        else None
    )
    return model


def predict_family(model: dict, rows: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    """Return uncalibrated predictions for one family's rows."""
    matrix = design(model["prep"], rows)
    stages = stage_of(rows["window_rank"]).to_numpy()
    fill = np.full(len(rows), np.nan)
    for stage, weights in model["fill"].items():
        mask = stages == stage
        fill[mask] = 1.0 / (1.0 + np.exp(-_linear(weights, matrix[mask])))
    if "fill_trees" in model:
        weight = spec.fill_trees
        trees = model["fill_trees"].predict_proba(matrix)[:, 1]
        fill = 1.0 / (1.0 + np.exp(-((1.0 - weight) * _logit(fill) + weight * _logit(trees))))

    clearing = _linear(model["clearing"], matrix)
    sigma = _apply_spread(model["clearing_spread"], rows, clearing)
    if "booster" in model:
        clearing = (1.0 - spec.gbm_blend) * clearing + spec.gbm_blend * model["booster"].predict(matrix)
    if "course_shifts" in model:
        clearing = clearing + rows["course"].map(model["course_shifts"]).fillna(0.0).to_numpy()

    if "levels" in model:
        median_levels = _apply_levels(model["levels"]["median"], matrix)
        # A section's min can't be above its median, so neither can any level of it.
        min_levels = np.minimum(_apply_levels(model["levels"]["min"], matrix), median_levels)
        output = {"fill_raw": fill, "mu_clear": clearing, "sig_clear": sigma}
        for name, levels in (("median", median_levels), ("min", min_levels)):
            middle = len(QUANTILE_LEVELS) // 2
            output[f"mu_{name}"] = levels[:, middle]
            output[f"sig_{name}"] = np.maximum((levels[:, middle + 2] - levels[:, middle - 2]) / BANDS[0][2], BAND_LOWEST)
            output.update(dict(zip(level_columns(name), levels.T)))
        return pd.DataFrame(output, index=rows.index)

    median = _linear(model["median"], matrix)
    gap = _linear(model["gap"], matrix)
    if "booster_median" in model:
        blend = spec.price_blend
        median = (1.0 - blend) * median + blend * model["booster_median"].predict(matrix)
        gap = (1.0 - blend) * gap + blend * model["booster_gap"].predict(matrix)
    gap = np.clip(gap, 0.0, None)
    is_r1 = rows["window_rank"].to_numpy() == features.R1W1_RANK
    if is_r1.any() and spec.r1_anchor_weight > 0:
        anchor = rows["log_anchor_median"].to_numpy()
        known = is_r1 & ~np.isnan(anchor)
        weight = spec.r1_anchor_weight
        median = np.where(known, weight * anchor + (1.0 - weight) * median, median)
    low = median - gap
    if "bands_median" in model:
        sig_median = _apply_bands(model["bands_median"], matrix)
        sig_min = _apply_bands(model["bands_min"], matrix)
    else:
        sig_median = _apply_spread(model["median_spread"], rows, median)
        sig_min = _apply_spread(model["min_spread"], rows, low)
    return pd.DataFrame(
        {
            "fill_raw": fill,
            "mu_clear": clearing,
            "sig_clear": sigma,
            "mu_median": median,
            "sig_median": sig_median,
            "mu_min": low,
            "sig_min": sig_min,
        },
        index=rows.index,
    )


def without_results(table: pd.DataFrame) -> pd.DataFrame:
    """Hide this term's results: popularity may only rest on earlier terms."""
    return table.assign(popular=table["popular_prior"])


def _recent(table: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    if spec.train_terms is None:
        return table
    return table[table["tidx"].isin(sorted(table["tidx"].unique())[-spec.train_terms :])]


def fit_blind(table: pd.DataFrame, spec: Spec) -> dict:
    """Fit the later-window family that uses nothing from the current term."""
    later = without_results(_recent(table, spec))
    later = later[later["window_rank"] > features.R1W1_RANK]
    columns = [column for column in features.LATER_NUMERIC + list(spec.add) + list(spec.blind_add) if column not in features.SAME_TERM]
    return fit_family(later, columns, spec)


def fit(table: pd.DataFrame, spec: Spec) -> dict:
    """Fit the Round 1 Window 1 and later-window families on the given rows."""
    table = _recent(table, spec)
    r1 = table[(table["window_rank"] == features.R1W1_RANK) & (table["tidx"] >= 1)]
    later = table[table["window_rank"] > features.R1W1_RANK]
    return {
        "r1": fit_family(r1, features.R1_NUMERIC, spec),
        "later": fit_family(later, features.LATER_NUMERIC + list(spec.add), spec),
    }


def predict(models: dict, rows: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    """Predict any mix of windows."""
    is_r1 = rows["window_rank"] == features.R1W1_RANK
    parts = []
    if is_r1.any():
        parts.append(predict_family(models["r1"], rows[is_r1], spec))
    if (~is_r1).any():
        parts.append(predict_family(models["later"], rows[~is_r1], spec))
    return pd.concat(parts).reindex(rows.index)


def walk_forward(table: pd.DataFrame, spec: Spec, last_term: int | None = None) -> pd.DataFrame:
    """Predict each term from strictly earlier terms only."""
    final = int(table["tidx"].max()) if last_term is None else last_term
    parts = []
    for term in range(FIRST_OOS_TERM, final + 1):
        rows = table[table["tidx"] == term]
        if rows.empty:
            continue
        cutoff = term if spec.freeze_at is None else min(term, spec.freeze_at)
        models = fit(table[table["tidx"] < cutoff], spec)
        predicted = predict(models, rows, spec)
        parts.append(rows.join(predicted))
    frame = pd.concat(parts)
    frame["bucket"] = bucket_of(frame["window_rank"])
    return frame


def walk_forward_blind(table: pd.DataFrame, spec: Spec, last_term: int | None = None) -> pd.DataFrame:
    """Predict later windows as if none of this term's results were known."""
    final = int(table["tidx"].max()) if last_term is None else last_term
    parts = []
    for term in range(FIRST_OOS_TERM, final + 1):
        rows = without_results(table[(table["tidx"] == term) & (table["window_rank"] > features.R1W1_RANK)])
        if rows.empty:
            continue
        parts.append(rows.join(predict_family(fit_blind(table[table["tidx"] < term], spec), rows, spec)))
    frame = pd.concat(parts)
    frame["bucket"] = bucket_of(frame["window_rank"])
    return frame


def _logit(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, 1e-4, 1.0 - 1e-4)
    return np.log(clipped / (1.0 - clipped))


def _quantile_grid(values: pd.Series) -> np.ndarray:
    return np.quantile(values.to_numpy(dtype=float), LEVELS)


def _pool(rows: pd.DataFrame, bucket: str) -> pd.DataFrame:
    """Use this window's rows, or borrow from similar windows when thin."""
    own = rows[rows["bucket"] == bucket]
    if len(own) >= MIN_POOL:
        return own
    if bucket == "R1W1":
        return rows[rows["bucket"] == "R1W1"]
    return rows[rows["window_rank"] > features.R1W1_RANK]


def _curve(knots: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Log price at each level, per row: straight lines between the modelled levels.

    Beyond the outer levels the line carries on to twice the last step, so the
    curve has ends for the rare result outside the 95% range.
    """
    low = knots[:, :1] - TAIL_STRETCH * (knots[:, 1:2] - knots[:, :1])
    high = knots[:, -1:] + TAIL_STRETCH * (knots[:, -1:] - knots[:, -2:-1])
    full = np.hstack([low, knots, high])
    levels = np.clip(levels, 0.0, 1.0)
    index = np.clip(np.searchsorted(KNOT_LEVELS, levels, side="right") - 1, 0, len(KNOT_LEVELS) - 2)
    weight = (levels - KNOT_LEVELS[index]) / (KNOT_LEVELS[index + 1] - KNOT_LEVELS[index])
    if levels.ndim == 1:
        return full[:, index] * (1.0 - weight) + full[:, index + 1] * weight
    rows = np.arange(len(full))[:, None]
    return full[rows, index] * (1.0 - weight) + full[rows, index + 1] * weight


def _positions(rows: pd.DataFrame, name: str, generator: np.random.Generator) -> np.ndarray:
    """Where each outcome fell in its own uncorrected distribution, from 0 to 1.

    A price on the e$10 floor matches a stretch of levels, so it takes a random
    place along that stretch (Dawid 1984; Czado, Gneiting and Held 2009).
    """
    curve = np.maximum(np.exp(_curve(rows[level_columns(name)].to_numpy(), LEVELS)), FLOOR)
    actual = np.exp(rows[f"log_{name}"].to_numpy())[:, None]
    below = (curve < actual - 1e-9).mean(axis=1)
    reached = (curve <= actual + 1e-9).mean(axis=1)
    return below + (reached - below) * generator.uniform(size=len(rows))


def fit_calibration(history: pd.DataFrame, spec: Spec) -> dict:
    """Learn calibration from rows scored by models that hadn't seen them."""
    history = history.copy()
    calibration: dict = {"platt": {}, "clear": {}, "median": {}, "min": {}}
    for bucket in BUCKETS:
        rows = _pool(history, bucket)
        if spec.recalibrate_fill and len(rows) >= 100 and rows["filled"].nunique() == 2:
            fitted = LogisticRegression(C=1000.0, max_iter=1000).fit(
                _logit(rows["fill_raw"].to_numpy()).reshape(-1, 1), rows["filled"].astype(int)
            )
            calibration["platt"][bucket] = (float(fitted.intercept_[0]), float(fitted.coef_[0][0]))
    history["p_fill"] = apply_platt(calibration, history)
    history["segment"] = segment_of(history)
    for bucket in BUCKETS:
        rows = _pool(history, bucket)
        filled = rows[rows["filled"] == 1.0]
        if len(filled):
            calibration["clear"][bucket] = _quantile_grid((filled["log_clearing"] - filled["mu_clear"]) / filled["sig_clear"])
        bids = rows[rows["had_bids"].astype(bool)]
        if has_levels(history) and len(bids):
            # Per window, the level each stated level really was in earlier terms.
            generator = np.random.default_rng(0)
            for name in PRICES:
                calibration[name][(bucket, "")] = np.quantile(_positions(bids, name, generator), LEVELS)
            continue
        for name, target in (("median", "log_median"), ("min", "log_min")):
            if bids.empty:
                continue
            score = (bids[target] - bids[f"mu_{name}"]) / bids[f"sig_{name}"]
            calibration[name][(bucket, "")] = _quantile_grid(score)
            for segment, group in score.groupby(bids["segment"]):
                if len(group) >= MIN_POOL:
                    calibration[name][(bucket, segment)] = _quantile_grid(group)
    return calibration


def apply_platt(calibration: dict, rows: pd.DataFrame) -> np.ndarray:
    """Recalibrate the fill chance per window."""
    output = rows["fill_raw"].to_numpy(dtype=float).copy()
    buckets = rows["bucket"].to_numpy()
    for bucket, (intercept, slope) in calibration["platt"].items():
        mask = buckets == bucket
        output[mask] = 1.0 / (1.0 + np.exp(-(intercept + slope * _logit(output[mask]))))
    return output


def segment_of(rows: pd.DataFrame) -> np.ndarray:
    """Popular and contested segments, used for the min and median ranges."""
    popular = rows["popular"].to_numpy() == 1.0
    contested = rows["p_fill"].to_numpy() >= 0.5
    return np.char.add(np.where(popular, "popular", "ordinary"), np.where(contested, "|contested", "|open"))


def score_term(oos: pd.DataFrame, term: int, spec: Spec, first_term: int = 4) -> pd.DataFrame:
    """Calibrate one term using only earlier out-of-sample rows."""
    history = oos[oos["tidx"] < (first_term if spec.frozen_calibration else term)]
    calibration = fit_calibration(history, spec)
    rows = oos[oos["tidx"] == term].copy()
    rows["p_fill"] = apply_platt(calibration, rows)
    rows["segment"] = segment_of(rows)
    rows.attrs["calibration"] = calibration
    rows.attrs["shortest"] = spec.shortest_range
    rows.attrs["middle_min"] = spec.middle_min
    return rows


def _grid_for(calibration: dict, name: str, bucket: str, segment: str = "") -> np.ndarray:
    grids = calibration[name]
    if name == "clear":
        return grids.get(bucket, grids.get("R1A W1"))
    return grids.get((bucket, segment), grids.get((bucket, "")))


def _by_group(rows: pd.DataFrame, calibration: dict, name: str, apply) -> np.ndarray:
    """Run `apply(grid, positions)` once per calibration group."""
    output = np.full(len(rows), np.nan)
    buckets = rows["bucket"].to_numpy()
    segments = rows["segment"].to_numpy() if name != "clear" else np.full(len(rows), "")
    frame = pd.DataFrame({"bucket": buckets, "segment": segments, "position": np.arange(len(rows))})
    for (bucket, segment), group in frame.groupby(["bucket", "segment"]):
        positions = group["position"].to_numpy()
        output[positions] = apply(_grid_for(calibration, name, bucket, segment), positions)
    return output


def win_chance(rows: pd.DataFrame, bids: np.ndarray) -> np.ndarray:
    """P(win) = P(seats don't fill) + P(fill) * P(clearing price is below the bid)."""
    calibration = rows.attrs["calibration"]
    scores = (np.log(bids) - rows["mu_clear"].to_numpy()) / rows["sig_clear"].to_numpy()
    below = _by_group(
        rows,
        calibration,
        "clear",
        lambda grid, positions: np.interp(scores[positions], grid + np.arange(201) * 1e-9, LEVELS, left=0.0, right=1.0),
    )
    fill = rows["p_fill"].to_numpy()
    return (1.0 - fill) + fill * below


def bid_for_chance(rows: pd.DataFrame, target: float) -> np.ndarray:
    """Return the cheapest bid rated at the target chance, rounded up to a cent."""
    calibration = rows.attrs["calibration"]
    fill = rows["p_fill"].to_numpy()
    needed = (target - (1.0 - fill)) / np.maximum(fill, 1e-6)
    score = _by_group(
        rows,
        calibration,
        "clear",
        lambda grid, positions: np.interp(np.clip(needed[positions], 0.0, 1.0), LEVELS, grid),
    )
    bids = np.exp(rows["mu_clear"].to_numpy() + rows["sig_clear"].to_numpy() * score) + 0.01
    bids = np.where(needed <= 0.0, FLOOR, bids)
    return np.maximum(np.ceil(np.round(bids * 100.0, 6)) / 100.0, FLOOR)


def _log_price(rows: pd.DataFrame, name: str, positions: np.ndarray, grid: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Log price at each calibrated level for the given rows: shape (rows, levels)."""
    if name != "clear" and has_levels(rows):
        knots = rows[level_columns(name)].to_numpy()[positions]
        return _curve(knots, np.interp(levels, LEVELS, grid))
    centre = rows[f"mu_{name}"].to_numpy()[positions, None]
    spread = rows[f"sig_{name}"].to_numpy()[positions, None]
    return centre + spread * np.interp(levels, LEVELS, grid)


def quantiles(rows: pd.DataFrame, name: str, levels: np.ndarray) -> np.ndarray:
    """A price's calibrated quantiles in e$, floored at the legal minimum."""
    calibration = rows.attrs["calibration"]
    output = np.full((len(rows), len(levels)), np.nan)
    buckets = rows["bucket"].to_numpy()
    segments = rows["segment"].to_numpy() if name != "clear" else np.full(len(rows), "")
    frame = pd.DataFrame({"bucket": buckets, "segment": segments, "position": np.arange(len(rows))})
    for (bucket, segment), group in frame.groupby(["bucket", "segment"]):
        positions = group["position"].to_numpy()
        grid = _grid_for(calibration, name, bucket, segment)
        output[positions] = np.maximum(np.exp(_log_price(rows, name, positions, grid, np.asarray(levels, dtype=float))), FLOOR)
    return output


def price_range(rows: pd.DataFrame, name: str, coverage: float) -> tuple[np.ndarray, np.ndarray]:
    """Return a range for the published min or median, or the clearing price.

    With the shortest-range setting, the range slides along the error pattern
    to the narrowest position in e$ that still covers `coverage`. A cheap section
    then uses e$10 up to its `coverage` level, because no price can be lower. A
    range wider than the likely range always contains it.
    """
    calibration = rows.attrs["calibration"]
    tail = 1.0 - coverage
    starts = np.linspace(0.0, tail, RANGE_STEPS) if rows.attrs.get("shortest") else np.array([tail / 2.0])
    low = np.full(len(rows), np.nan)
    high = np.full(len(rows), np.nan)
    inner = price_range(rows, name, LIKELY_RANGE) if coverage > LIKELY_RANGE + 1e-9 and rows.attrs.get("shortest") else None
    buckets = rows["bucket"].to_numpy()
    segments = rows["segment"].to_numpy() if name != "clear" else np.full(len(rows), "")
    frame = pd.DataFrame({"bucket": buckets, "segment": segments, "position": np.arange(len(rows))})
    for (bucket, segment), group in frame.groupby(["bucket", "segment"]):
        positions = group["position"].to_numpy()
        grid = _grid_for(calibration, name, bucket, segment)
        low_e = np.maximum(np.exp(_log_price(rows, name, positions, grid, starts)), FLOOR)
        high_e = np.maximum(np.exp(_log_price(rows, name, positions, grid, starts + coverage)), FLOOR)
        width = high_e - low_e
        if inner is not None:
            contains = (low_e <= inner[0][positions, None] + 1e-9) & (high_e >= inner[1][positions, None] - 1e-9)
            width = np.where(contains, width, np.inf)
        best = np.argmin(width, axis=1)
        index = np.arange(len(positions))
        low[positions] = low_e[index, best]
        high[positions] = high_e[index, best]
    return low, high


def typical(rows: pd.DataFrame, name: str) -> np.ndarray:
    """Return the central estimate of a price, floored at the legal minimum.

    The min sits at the middle of its error pattern, because the error measured
    here is absolute and the middle minimises it (Gneiting 2011). It can't pass
    the median.
    """
    if name != "clear" and has_levels(rows):
        # The middle of the calibrated distribution, which minimises the typical miss.
        value = quantiles(rows, name, np.array([0.5]))[:, 0]
        return value if name == "median" else np.minimum(value, typical(rows, "median"))
    value = np.maximum(np.exp(rows[f"mu_{name}"].to_numpy()), FLOOR)
    if name != "min" or not rows.attrs.get("middle_min"):
        return value
    shift = _by_group(rows, rows.attrs["calibration"], "min", lambda grid, positions: np.full(len(positions), grid[MIDDLE_LEVEL]))
    middle = np.exp(rows["mu_min"].to_numpy() + rows["sig_min"].to_numpy() * shift)
    return np.minimum(np.maximum(middle, FLOOR), typical(rows, "median"))


def with_spec(spec: Spec, **changes) -> Spec:
    """Copy a spec with some settings changed."""
    return replace(spec, **changes)
