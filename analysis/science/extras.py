"""Candidate features. All use only what is published before a window opens."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bossbid.features import prior_terms


def _history_stat(rows: pd.DataFrame, keys: list[str], value: str, name: str, how: str = "std", same_type: bool = True) -> pd.DataFrame:
    tables = []
    terms_all = rows["tidx"]
    for tidx in sorted(rows["tidx"].unique()):
        if same_type:
            terms = prior_terms(terms_all, tidx)
        else:
            terms = [t for t in sorted(terms_all.unique()) if t < tidx and (t - tidx) % 2 == 1][-3:]
        if not terms:
            continue
        past = rows[rows["tidx"].isin(terms)]
        out = past.groupby(keys, dropna=False)[value].agg(how).rename(name).reset_index()
        out["tidx"] = tidx
        tables.append(out)
    return pd.concat(tables, ignore_index=True)


def add(table: pd.DataFrame) -> pd.DataFrame:
    table = table.sort_values(["tidx", "window_rank", "course", "section"]).reset_index(drop=True)
    rows = table.copy()
    # A. Same-section and same-course results from the previous window.
    ordered = rows.sort_values(["tidx", "course", "section", "window_rank"])
    table.loc[ordered.index, "prev_log_median"] = ordered.groupby(["tidx", "course", "section"])["log_median"].shift(1)
    table["prev_gap"] = (table["prev_log_median"] - table["prev_log_min"]).clip(lower=0)
    window = rows.groupby(["tidx", "course", "window_rank"]).agg(m=("log_median", "mean"), l=("log_min", "mean"), s=("log_median", "std")).reset_index()
    window = window.sort_values(["tidx", "course", "window_rank"])
    grouped = window.groupby(["tidx", "course"])
    window["course_prev_log_median"] = grouped["m"].shift(1)
    window["course_prev_log_min"] = grouped["l"].shift(1)
    window["course_prev_spread"] = grouped["s"].shift(1)
    table = table.merge(window[["tidx", "course", "window_rank", "course_prev_log_median", "course_prev_log_min", "course_prev_spread"]], on=["tidx", "course", "window_rank"], how="left")
    pair = rows.groupby(["tidx", "course", "instructor", "window_rank"], dropna=False)["log_median"].mean().rename("m").reset_index()
    pair = pair.sort_values(["tidx", "course", "instructor", "window_rank"])
    pair["twin_prev_log_median"] = pair.groupby(["tidx", "course", "instructor"], dropna=False)["m"].shift(1)
    table = table.merge(pair[["tidx", "course", "instructor", "window_rank", "twin_prev_log_median"]], on=["tidx", "course", "instructor", "window_rank"], how="left")

    # B. Volatility of past prices (ARCH logic: past swings predict future swings).
    table = table.merge(_history_stat(rows, ["course", "window_group"], "log_median", "h_vol"), on=["course", "window_group", "tidx"], how="left")
    table = table.merge(_history_stat(rows, ["course", "instructor", "window_group"], "log_median", "h_pair_vol"), on=["course", "instructor", "window_group", "tidx"], how="left")
    table = table.merge(_history_stat(rows, ["course"], "log_median", "h_course_any_vol"), on=["course", "tidx"], how="left")

    # C. Partial pooling of history (Efron and Morris): prof-course pulled to course.
    for strength in (2, 5):
        for name in ("log_median", "log_min", "log_clearing"):
            pair_value = table[f"h_pair_{name}"]
            course_value = table[f"h_course_{name}"]
            weight = table["h_pair_n"].fillna(0) / (table["h_pair_n"].fillna(0) + strength)
            table[f"pp{strength}_{name}"] = (weight * pair_value.fillna(course_value) + (1 - weight) * course_value).fillna(pair_value)

    # D. Colder starts: opposite-term history, department and level.
    table = table.merge(_history_stat(rows, ["course", "window_group"], "log_median", "h_other_log_median", "mean", same_type=False), on=["course", "window_group", "tidx"], how="left")
    table["dept"] = table["course"].str.extract(r"^([A-Z]+)")[0]
    table["level"] = table["course"].str.extract(r"(\d)")[0].fillna("0")
    rows = table.copy()
    table = table.merge(_history_stat(rows, ["dept", "level", "window_group"], "log_median", "h_dept_log_median", "mean"), on=["dept", "level", "window_group", "tidx"], how="left")

    # E. Trend: latest same-type term against the older ones (exponential smoothing).
    latest = []
    for tidx in sorted(rows["tidx"].unique()):
        terms = prior_terms(rows["tidx"], tidx)
        if terms:
            part = rows[rows["tidx"] == terms[-1]].groupby(["course", "window_group"])["log_median"].mean().rename("h_last_log_median").reset_index()
            part["tidx"] = tidx
            latest.append(part)
    table = table.merge(pd.concat(latest), on=["course", "window_group", "tidx"], how="left")
    table["h_trend"] = table["h_last_log_median"] - table["h_course_log_median"]

    # F. Supply shock: fewer seats than this course usually offers in this window.
    past_supply = _history_stat(
        rows.groupby(["tidx", "course", "window_group", "window_rank"])["open_seats"].sum().reset_index(), ["course", "window_group"], "open_seats", "h_supply", "mean"
    )
    table = table.merge(past_supply, on=["course", "window_group", "tidx"], how="left")
    table["supply_shock"] = np.log1p(table["course_open"]) - np.log1p(table["h_supply"])
    table["seat_ratio"] = (table["open_seats"] / table["capacity"].clip(lower=1)).clip(0, 2)

    # G. Market state this term so far (a simple Kalman-style running level):
    # how far prices in earlier windows of this term ran from their own history.
    table["gap_to_history"] = table["log_median"] - table["h_log_median"]
    state = {}
    for tidx, group in table.groupby("tidx"):
        known = group[group["gap_to_history"].notna()]
        for rank in group["window_rank"].unique():
            seen = known[known["window_rank"] < rank]["gap_to_history"]
            state[(tidx, rank)] = (float(seen.sum() / (len(seen) + 50.0)), len(seen))
    keys = list(zip(table["tidx"], table["window_rank"]))
    table["term_state"] = [state[key][0] for key in keys]
    return table
