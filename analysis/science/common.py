"""Shared scoring for the method trials: every method faces the same test.

Primary score is CRPS in e$ (Gneiting and Raftery 2007): a strictly proper score
that rewards ranges which are both accurate and narrow, so it cannot be gamed.
It is estimated as twice the average pinball loss over 19 quantiles.
"""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bossbid import bench, features, io, model

CACHE = Path(sys.argv[0]).resolve().parent / ".cache"
CACHE.mkdir(exist_ok=True)
EVAL_TERMS = [4, 5, 6, 7]
LEVELS = np.round(np.arange(0.05, 0.96, 0.05), 2)


def table() -> pd.DataFrame:
    path = CACHE / "table.pkl"
    if path.exists():
        return pd.read_pickle(path)
    frame = features.build_features(io.load_dev())
    frame.to_pickle(path)
    return frame


def baseline() -> pd.DataFrame:
    path = CACHE / "baseline.pkl"
    if path.exists():
        return pd.read_pickle(path)
    started = time.time()
    oos = model.walk_forward(table(), model.PRODUCTION)
    print(f"baseline walk-forward {time.time() - started:.0f}s", flush=True)
    oos.to_pickle(path)
    return oos


def quantiles(rows: pd.DataFrame, name: str, levels: np.ndarray = LEVELS) -> np.ndarray:
    """Quantiles of a price in e$, from the calibrated error pattern."""
    calibration = rows.attrs["calibration"]
    output = np.full((len(rows), len(levels)), np.nan)
    frame = pd.DataFrame({"bucket": rows["bucket"].to_numpy(), "segment": rows["segment"].to_numpy(), "position": np.arange(len(rows))})
    centre = rows[f"mu_{name}"].to_numpy()
    spread = rows[f"sig_{name}"].to_numpy()
    for (bucket, segment), group in frame.groupby(["bucket", "segment"]):
        positions = group["position"].to_numpy()
        grid = np.interp(levels, model.LEVELS, model._grid_for(calibration, name, bucket, segment))
        output[positions] = np.maximum(np.exp(centre[positions, None] + spread[positions, None] * grid), model.FLOOR)
    return output


def row_scores(rows: pd.DataFrame, name: str, spec: model.Spec) -> pd.DataFrame:
    """Per-row scores for one price on the rows that received bids."""
    rows = rows.copy()
    calibration = rows.attrs["calibration"]
    rows.attrs["calibration"] = calibration
    rows.attrs["shortest"] = spec.shortest_range
    keep = rows["had_bids"].astype(bool).to_numpy()
    actual = rows["min_bid" if name == "min" else "median_bid"].to_numpy(dtype=float)
    q = quantiles(rows, name)
    point = np.maximum(np.exp(rows[f"mu_{name}"].to_numpy()), model.FLOOR)
    if "point_shift_" + name in rows:
        point = np.maximum(np.exp(rows[f"mu_{name}"].to_numpy() + rows["point_shift_" + name].to_numpy()), model.FLOOR)
    diff = actual[:, None] - q
    pinball = np.maximum(LEVELS * diff, (LEVELS - 1.0) * diff)
    low80, high80 = model.price_range(rows, name, 0.80)
    low95, high95 = model.price_range(rows, name, 0.95)
    result = pd.DataFrame(
        {
            "tidx": rows["tidx"].to_numpy(),
            "course": rows["course"].to_numpy(),
            "bucket": rows["bucket"].to_numpy(),
            "contested": rows["p_fill"].to_numpy() >= 0.5,
            "popular": rows["popular"].to_numpy() == 1.0,
            "crps": 2.0 * pinball.mean(axis=1),
            "abs_error": np.abs(point - actual),
            "inside80": (actual >= low80 - 1e-9) & (actual <= high80 + 1e-9),
            "inside95": (actual >= low95 - 1e-9) & (actual <= high95 + 1e-9),
            "width80": high80 - low80,
            "width95": high95 - low95,
            "low80": low80,
            "high80": high80,
            "low95": low95,
            "high95": high95,
            "actual": actual,
        },
        index=rows.index,
    )
    return result[keep]


def score(oos: pd.DataFrame, spec: model.Spec = model.PRODUCTION, terms: list[int] = EVAL_TERMS) -> dict:
    """Score a walk-forward frame, using only earlier terms for calibration."""
    output = {"min": [], "median": []}
    for term in terms:
        rows = model.score_term(oos, term, spec)
        for name in output:
            output[name].append(row_scores(rows, name, spec))
    return {name: pd.concat(parts) for name, parts in output.items()}


def winkler(rows: pd.DataFrame, coverage: int) -> np.ndarray:
    """Interval score (Winkler 1972): width plus a penalty for each miss."""
    low, high = rows[f"low{coverage}"].to_numpy(), rows[f"high{coverage}"].to_numpy()
    actual = rows["actual"].to_numpy()
    alpha = 1.0 - coverage / 100.0
    return (high - low) + 2.0 / alpha * (np.maximum(low - actual, 0.0) + np.maximum(actual - high, 0.0))


def summary(scores: dict, mask=None) -> pd.DataFrame:
    lines = []
    for name, rows in scores.items():
        chosen = rows if mask is None else rows[mask(rows)]
        lines.append(
            {
                "price": name,
                "rows": len(chosen),
                "CRPS": chosen["crps"].mean(),
                "MAE": chosen["abs_error"].mean(),
                "typical": chosen["abs_error"].median(),
                "within10": (chosen["abs_error"] <= 10).mean(),
                "held80": chosen["inside80"].mean(),
                "width80": chosen["width80"].mean(),
                "held95": chosen["inside95"].mean(),
                "width95": chosen["width95"].mean(),
            }
        )
    return pd.DataFrame(lines)


def compare(base: dict, other: dict, column: str = "crps", draws: int = 2000, seed: int = 0) -> dict:
    """Paired comparison: gain per term and a bootstrap over courses.

    Sections of one course are correlated, so whole courses are resampled, the
    block bootstrap counterpart of a Diebold-Mariano test.
    """
    result = {}
    generator = np.random.default_rng(seed)
    for name in base:
        joined = base[name][["tidx", "course", column]].join(other[name][[column]], rsuffix="_new", how="inner")
        joined["gain"] = joined[column] - joined[f"{column}_new"]
        by_term = joined.groupby("tidx")["gain"].mean()
        totals = joined.groupby("course")["gain"].agg(["sum", "size"])
        picks = generator.integers(0, len(totals), (draws, len(totals)))
        sums = totals["sum"].to_numpy()[picks].sum(axis=1)
        sizes = totals["size"].to_numpy()[picks].sum(axis=1)
        means = sums / sizes
        low, high = np.quantile(means, [0.025, 0.975])
        share = float((means <= 0).mean())
        result[name] = {
            "base": float(joined[column].mean()),
            "new": float(joined[f"{column}_new"].mean()),
            "gain_pct": float(joined["gain"].mean() / joined[column].mean() * 100.0),
            "ci": (float(low), float(high)),
            "p": max(share, 1.0 / draws),
            "terms_better": int((by_term > 0).sum()),
            "terms": len(by_term),
        }
    return result


def show(name: str, base: dict, other: dict) -> None:
    gains = compare(base, other)
    parts = []
    for price, entry in gains.items():
        parts.append(
            f"{price}: {entry['gain_pct']:+.2f}% [{entry['ci'][0]:+.3f},{entry['ci'][1]:+.3f}] p={entry['p']:.3f} terms {entry['terms_better']}/{entry['terms']}"
        )
    print(f"{name:48s} " + " | ".join(parts), flush=True)
