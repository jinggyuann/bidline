"""Export everything the static app needs to `web/public/data/`.

The core bundle holds the fitted models and calibration. Each course and each
replayed term has its own small file, loaded on demand. Every number shown in
the app comes from here or from `web/src/model.js`, which reproduces
`model.py` exactly; `tests/test_parity.py` enforces that.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from . import bench, features, io, model

WEB_DATA = io.ROOT / "web" / "public" / "data"
PARITY_PATH = io.ROOT / "tests" / "fixtures" / "parity.json"
CHANCES = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
BID_GRID = [10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150]


def _round(value, places: int | None = 6):
    """Convert numpy values to compact plain numbers. `None` keeps them exact."""
    if isinstance(value, dict):
        return {str(key): _round(item, places) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round(item, places) for item in value]
    if isinstance(value, np.ndarray):
        return [_round(item, places) for item in value.tolist()]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return None
        return float(value) if places is None else round(float(value), places)
    return value


def _dump(path: Path, payload) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    path.write_text(text)
    return len(text)


def _spread(spread: dict | None) -> dict | None:
    if spread is None:
        return None
    return {"mean": spread["mean"], "std": spread["std"], "weights": spread["weights"]}


def _packed(features: list, thresholds: list, lefts: list, rights: list, values: list) -> dict:
    """One tree as plain arrays. A child below zero is a leaf: -1 is leaf 0.

    Leaf values can be shortened, but thresholds can't.
    """
    return {"f": features, "t": thresholds, "l": lefts, "r": rights, "v": [round(float(value), 9) for value in values]}


def _trees(booster) -> dict:
    """Flatten scikit-learn boosted trees into plain arrays for the browser."""
    trees = []
    for stage in booster._predictors:
        nodes = stage[0].nodes
        leaf = nodes["is_leaf"].astype(bool)
        # Branches and leaves are numbered separately, in the order they appear.
        number = np.where(leaf, -np.cumsum(leaf), np.cumsum(~leaf) - 1)
        branches = np.flatnonzero(~leaf)
        trees.append(
            _packed(
                nodes["feature_idx"][branches].tolist(),
                nodes["num_threshold"][branches].tolist(),
                number[nodes["left"][branches]].tolist(),
                number[nodes["right"][branches]].tolist(),
                nodes["value"][leaf].tolist(),
            )
        )
    baseline = np.ravel(booster._baseline_prediction)[0]
    return {"baseline": float(baseline), "trees": trees}


def _light_trees(fitted) -> dict:
    """Flatten LightGBM trees the same way. Its starting value is inside the first tree."""
    trees = []
    for tree in fitted.booster_.dump_model()["tree_info"]:
        features, thresholds, lefts, rights, values = [], [], [], [], {}

        def walk(node: dict) -> int:
            if "leaf_index" in node or "split_index" not in node:
                values[node.get("leaf_index", 0)] = node["leaf_value"]
                return -node.get("leaf_index", 0) - 1
            if node["decision_type"] != "<=":
                raise ValueError("only numeric splits are exported")
            index = node["split_index"]
            while len(features) <= index:
                features.append(0), thresholds.append(0.0), lefts.append(0), rights.append(0)
            features[index], thresholds[index] = node["split_feature"], node["threshold"]
            lefts[index], rights[index] = walk(node["left_child"]), walk(node["right_child"])
            return index

        walk(tree["tree_structure"])
        trees.append(_packed(features, thresholds, lefts, rights, [values[index] for index in range(len(values))]))
    return {"baseline": 0.0, "trees": trees}


def _boosters(payload: dict) -> list[dict]:
    return [payload["fill_trees"], payload["booster"]] + [item for name in model.PRICES for item in payload["levels"][name]]


def _share_thresholds(payload: dict) -> dict:
    """Store each distinct threshold once per family; trees then hold its position.

    A family's models split on the same few thousand values, and an exact
    threshold is about 19 characters, so this cuts the file by about a third.
    """
    cuts = sorted({value for booster in _boosters(payload) for tree in booster["trees"] for value in tree["t"]})
    position = {value: index for index, value in enumerate(cuts)}
    for booster in _boosters(payload):
        for tree in booster["trees"]:
            tree["t"] = [position[value] for value in tree["t"]]
    payload["cuts"] = cuts
    return payload


def tree_sum(packed: dict, matrix: np.ndarray, cuts: list) -> np.ndarray:
    """Run exported trees in Python, exactly as the browser does. Used by the tests."""
    total = np.full(len(matrix), packed["baseline"])
    for tree in packed["trees"]:
        values = np.asarray(tree["v"])
        if not tree["f"]:
            total += values[0]
            continue
        feature, threshold = np.asarray(tree["f"]), np.asarray(cuts)[np.asarray(tree["t"])]
        left, right = np.asarray(tree["l"]), np.asarray(tree["r"])
        node = np.zeros(len(matrix), dtype=int)
        active = np.ones(len(matrix), dtype=bool)
        while active.any():
            at = node[active]
            goes_left = matrix[active, feature[at]] <= threshold[at]
            node[active] = np.where(goes_left, left[at], right[at])
            active = node >= 0
        total += values[-node - 1]
    return total


def export_family(family: dict) -> dict:
    prep = family["prep"]
    return _share_thresholds({
        "columns": prep["columns"],
        "medians": prep["medians"],
        "missing": prep["missing"],
        "mean": prep["mean"],
        "std": prep["std"],
        "fill": family["fill"],
        "fill_trees": _trees(family["fill_trees"]),
        "clearing": family["clearing"],
        "clearing_spread": _spread(family["clearing_spread"]),
        "booster": _trees(family["booster"]),
        "levels": {name: [_light_trees(fitted) for fitted in family["levels"][name]] for name in model.PRICES},
    })


def export_calibration(calibration: dict) -> dict:
    """Per window: the fill correction, the clearing error pattern and the level maps."""
    return {
        "platt": {bucket: list(pair) for bucket, pair in calibration["platt"].items()},
        "clear": calibration["clear"],
        "median": {bucket: grid for (bucket, _), grid in calibration["median"].items()},
        "min": {bucket: grid for (bucket, _), grid in calibration["min"].items()},
    }


def prior_of(table: pd.DataFrame, target: int) -> pd.DataFrame:
    terms = features.prior_terms(table["tidx"], target)
    return table[table["tidx"].isin(terms)]


def history_entry(rows: pd.DataFrame) -> dict:
    """Summarise past outcomes the way `features._history_table` does."""
    return {
        "lc": rows["log_clearing"].mean(),
        "lmin": rows["log_min"].mean(),
        "lmed": rows["log_median"].mean(),
        "fill": rows["filled"].mean(),
    }


def department_history(table: pd.DataFrame, target: int) -> dict:
    """Average log median by department, level and window for one target term."""
    past = prior_of(table, target)
    means = past.groupby(["dept", "level", "window_group"])["log_median"].mean().dropna()
    result: dict = {}
    for (dept, level, group), value in means.items():
        result.setdefault(f"{dept}|{level}", {})[group] = value
    return result


def course_lookups(course_rows: pd.DataFrame, all_rows: pd.DataFrame, target: int, departments: dict) -> dict:
    """Build the history a scenario needs for one course and one target term."""
    terms = features.prior_terms(all_rows["tidx"], target)
    past = course_rows[course_rows["tidx"].isin(terms)]
    result: dict = {"course": {}, "pair": {}, "anchor": {}, "course_anchor": None}
    other = course_rows[course_rows["tidx"].isin(features.opposite_terms(all_rows["tidx"], target))]
    result["other"] = other.groupby("window_group")["log_median"].mean().dropna().to_dict()
    result["dept"] = departments.get(f"{course_rows['dept'].iloc[0]}|{course_rows['level'].iloc[0]}", {})
    for group, rows in past.groupby("window_group"):
        result["course"][group] = history_entry(rows)
    for (instructor, group), rows in past.groupby(["instructor", "window_group"]):
        result["pair"].setdefault(instructor, {})[group] = history_entry(rows)
    r1 = past[past["window_rank"] == features.R1W1_RANK].copy()
    if len(r1):
        r1["median_value"] = r1["median_bid"].fillna(10.0)
        r1["min_value"] = r1["min_bid"].fillna(10.0)
        for instructor, rows in r1.groupby("instructor"):
            latest = rows[rows["tidx"] == rows["tidx"].max()]
            result["anchor"][instructor] = [latest["median_value"].mean(), latest["min_value"].mean()]
        latest = r1[r1["tidx"] == r1["tidx"].max()]
        result["course_anchor"] = [latest["median_value"].mean(), latest["min_value"].mean()]
    course_left, pair_left = features.leftover_summary(course_rows[course_rows["tidx"] < target])
    result["left"] = {instructor: [row.h_left_fill, row.h_left_log_clearing] for (_, instructor), row in pair_left.iterrows()}
    result["course_left"] = None if course_left.empty else course_left.iloc[0].tolist()
    return result


def default_inputs(course_rows: pd.DataFrame, target: int) -> dict:
    """Prefill a scenario from the latest same-type term of this course."""
    same_type = course_rows[(course_rows["tidx"] % 2 == target % 2) & (course_rows["tidx"] < target)]
    if same_type.empty:
        return {"term": None, "sections": []}
    term = int(same_type["tidx"].max())
    rows = same_type[same_type["tidx"] == term]
    sections = []
    for section, group in rows.groupby("section"):
        group = group.sort_values("window_rank")
        windows = {
            str(int(row.window_rank)): [int(row.open_seats), _round(row.min_bid, 2), _round(row.median_bid, 2), int(row.filled), int(row.after_vacancy)]
            for row in group.itertuples(index=False)
        }
        sections.append({"section": section, "instructor": group["instructor"].iloc[0], "capacity": int(group["capacity"].iloc[0]), "windows": windows})
    return {"term": bench.TERM_NAMES[term], "sections": sections}


def course_history(frame: pd.DataFrame, course: str) -> list[list]:
    """One row per section-window for the course profile's charts."""
    rows = frame[(frame["course"] == course) & frame["regular_term"] & (frame["window_kind"] == "regular") & ~frame["sealed_hidden"]]
    rows = rows.sort_values(["tidx", "window_rank", "section"])
    return [
        [int(row.tidx), int(row.window_rank), row.section, row.instructor if isinstance(row.instructor, str) else None, int(row.seats), int(row.after_vacancy), _round(row.min_bid, 2), _round(row.median_bid, 2), int(row.capacity)]
        for row in rows.itertuples(index=False)
    ]


def scenario_features(scenario: dict, lookups: dict, target: int, prof_history: dict) -> dict:
    """Build a feature row from student inputs. `web/src/model.js` mirrors this."""
    rank = scenario["rank"]
    is_r1 = rank == features.R1W1_RANK
    group = {11: "R1 W1", 12: "R1 W2+", 21: "R1A W1", 22: "R1A W2", 23: "R1A W3", 31: "R1B W1", 32: "R1B W2", 61: "R2 W1", 62: "R2 W2+", 63: "R2 W2+", 71: "R2A", 72: "R2A", 73: "R2A"}[rank]
    instructor = scenario.get("instructor")
    seats_seen = max(scenario["seats"], 0)
    seats = max(seats_seen, 1)
    nan = float("nan")
    row: dict = {"window_rank": rank, "course": scenario["course"], "bucket": str(model.bucket_of(pd.Series([rank])).iloc[0])}
    row["log_seats"] = np.log(seats)
    row["one_seat"] = float(seats == 1)
    row["two_seats"] = float(seats == 2)
    row["few_seats"] = float(3 <= seats <= 4)
    round_two = float(rank >= 60)
    row["one_seat_r2"] = row["one_seat"] * round_two
    row["two_seats_r2"] = row["two_seats"] * round_two
    row["seat_le3"] = float(seats <= 3)
    row["zero_at_open"] = float(seats_seen <= 0)
    row["core_module"] = float(scenario["course"].startswith("COR"))
    row["open_to_all"] = float(rank >= 31)
    row["core_before_open"] = row["core_module"] * (1.0 - row["open_to_all"])

    course_open = max(scenario.get("course_open") or seats, seats)
    prof_other = max(scenario.get("prof_other_open") or 0, 0)
    row["log_course_open"] = np.log1p(course_open)
    row["log_prof_other_open"] = np.log1p(prof_other)
    row["seat_share"] = seats / max(course_open, 1)
    row["log_sections"] = np.log(max(scenario.get("sections") or 1, 1))

    r1 = scenario.get("r1") if not is_r1 else None
    row["has_r1"] = float(r1 is not None)
    row["log_r1_median"] = np.log(r1["median"]) if r1 else nan
    row["log_r1_min"] = np.log(r1["min"]) if r1 else nan
    row["r1_left_share"] = float(np.clip(r1["left"] / max(r1["seats"], 1), 0, 1)) if r1 else nan

    pair = lookups["pair"].get(instructor, {}).get(group) if instructor else None
    course = lookups["course"].get(group)
    def pick(key: str) -> float:
        value = pair.get(key) if pair else None
        if value is None or (isinstance(value, float) and np.isnan(value)):
            value = course.get(key) if course else None
        return nan if value is None else float(value)
    row["h_log_clearing"] = pick("lc")
    row["h_log_min"] = pick("lmin")
    row["h_log_median"] = pick("lmed")
    row["h_fill"] = pick("fill")
    row["h_missing"] = float(np.isnan(row["h_log_clearing"]))
    row["h_gap"] = max(row["h_log_median"] - row["h_log_min"], 0.0) if not np.isnan(row["h_log_median"] - row["h_log_min"]) else nan
    row["h_prof_log_clearing"] = prof_history.get(instructor, {}).get(group, nan) if instructor else nan
    row["h_other_log_median"] = lookups.get("other", {}).get(group, nan)
    row["h_dept_log_median"] = lookups.get("dept", {}).get(group, nan)

    previous = scenario.get("previous") if not is_r1 else None
    row["prev_had_seats"] = float(previous is not None)
    row["prev_filled"] = float(previous["filled"]) if previous else nan
    row["prev_log_clearing"] = np.log(previous["price"]) if previous and previous.get("price") else nan
    row["prev_log_min"] = np.log(previous["min"]) if previous and previous.get("min") else nan
    row["prev_log_median"] = np.log(previous["median"]) if previous and previous.get("median") else nan
    row["prev_gap"] = max(row["prev_log_median"] - row["prev_log_min"], 0.0) if not np.isnan(row["prev_log_median"] - row["prev_log_min"]) else nan

    anchor = lookups["anchor"].get(instructor) if instructor else None
    level = 0 if anchor else 1
    if anchor is None:
        anchor = lookups.get("course_anchor")
    if anchor is None:
        level = 2
    row["anchor_level"] = float(level)
    row["log_anchor_median"] = np.log(anchor[0]) if anchor else nan
    row["log_anchor_min"] = np.log(anchor[1]) if anchor else nan
    row["anchor_gap"] = max(row["log_anchor_median"] - row["log_anchor_min"], 0.0) if anchor else nan
    row["anchor_x_seats"] = row["log_anchor_median"] * row["log_seats"]
    left = lookups.get("left", {}).get(instructor) if instructor else None
    left = left or lookups.get("course_left") or [nan, nan]
    row["h_left_fill"] = nan if left[0] is None else float(left[0])
    row["h_left_log_clearing"] = nan if left[1] is None else float(left[1])
    row["blind"] = not is_r1 and not scenario.get("same_term")
    known = r1["median"] if r1 and not row["blind"] else (anchor[0] if anchor else nan)
    row["popular"] = float(known >= features.POPULAR_MEDIAN)
    row["t2"] = float(target % 2 == 1)
    row["tidx"] = float(target)
    for name in features.WINDOW_GROUPS:
        row[f"group_{name}"] = float(group == name)
    return row


def chance_error(rows: pd.DataFrame) -> dict:
    """How far stated chances strayed from real wins, in points, by window.

    Measured per term and setting, on bids above the legal floor. The value is
    the 90th percentile of the gap, so the app can say how far a chance can be off.
    """
    result = {}
    for bucket, group in rows.groupby("bucket"):
        gaps = []
        for _, term_rows in group.groupby("tidx"):
            for setting in CHANCES:
                column = f"bid_{setting:.2f}"
                chosen = term_rows[term_rows[column] > model.FLOOR]
                if len(chosen) >= 30:
                    gaps.append(abs(float((chosen[column] >= chosen["price_needed"] - 1e-9).mean()) - setting))
        if gaps:
            result[bucket] = round(float(np.quantile(gaps, 0.9)) * 100.0, 1)
    return result


def said_rows(rows: pd.DataFrame) -> dict:
    """What the model said against what happened, grouped by course."""
    result: dict = {}
    keep = ["course", "tidx", "window_rank", "section", "min_lo_80", "min_hi_80", "min_bid", "median_lo_80", "median_hi_80", "median_bid"]
    for row in rows[keep].itertuples(index=False):
        result.setdefault(row.course, []).append(
            [int(row.tidx), int(row.window_rank), row.section, _round(row.min_lo_80, 2), _round(row.min_hi_80, 2), _round(row.min_bid, 2), _round(row.median_lo_80, 2), _round(row.median_hi_80, 2), _round(row.median_bid, 2)]
        )
    return result


def comparable_rows(rows: pd.DataFrame) -> dict:
    """Past cases by window and predicted price band, for the proof charts."""
    bands = (np.floor(rows["pred_median"].to_numpy() / 10.0) * 10.0).clip(10, 100).astype(int)
    chosen = rows.assign(band=bands)
    files = {}
    for bucket, group in chosen.groupby("bucket"):
        files[bucket] = {
            "columns": ["term", "price_needed", "filled"],
            "bands": {
                str(band): [[int(row.tidx), _round(row.price_needed, 2), int(row.filled)] for row in items[["tidx", "price_needed", "filled"]].itertuples(index=False)]
                for band, items in group.groupby("band")
            },
        }
    return files


def replay_payload(rows: pd.DataFrame) -> dict:
    """Compact table of predictions against outcomes for one term."""
    columns = ["course", "section", "instructor", "rank", "seats", "p_fill", "min", "min_lo", "min_hi", "median", "median_lo", "median_hi", "bid_50", "bid_60", "bid_70", "bid_80", "bid_90", "bid_95", "actual_min", "actual_median", "price_needed", "filled"]
    rows = rows.rename(columns={f"bid_{setting:.2f}": f"bid_{int(setting * 100)}" for setting in CHANCES})
    keep = ["course", "section", "instructor", "window_rank", "open_seats", "p_fill", "pred_min", "min_lo_80", "min_hi_80", "pred_median", "median_lo_80", "median_hi_80", "bid_50", "bid_60", "bid_70", "bid_80", "bid_90", "bid_95", "min_bid", "median_bid", "price_needed", "filled"]
    table = []
    for row in rows[keep].itertuples(index=False):
        table.append(
            [
                row.course,
                row.section,
                row.instructor if isinstance(row.instructor, str) else None,
                int(row.window_rank),
                int(row.open_seats),
                _round(row.p_fill, 3),
                _round(row.pred_min, 2),
                _round(row.min_lo_80, 2),
                _round(row.min_hi_80, 2),
                _round(row.pred_median, 2),
                _round(row.median_lo_80, 2),
                _round(row.median_hi_80, 2),
                _round(row.bid_50, 2),
                _round(row.bid_60, 2),
                _round(row.bid_70, 2),
                _round(row.bid_80, 2),
                _round(row.bid_90, 2),
                _round(row.bid_95, 2),
                _round(row.min_bid, 2),
                _round(row.median_bid, 2),
                _round(row.price_needed, 2),
                int(row.filled),
            ]
        )
    return {"columns": columns, "rows": table}


def parity_scenarios(table: pd.DataFrame, target: int) -> list[dict]:
    """Fixed scenarios, including the brief's FNCE101 case."""
    r1 = {"median": 45.0, "min": 30.0, "left": 16, "seats": 40}
    previous = {"filled": 0, "price": None, "min": 25.0, "median": 31.0}
    common = [course for course in table[table["t2"] == 1]["course"].value_counts().index if course != "FNCE101"]
    core = [course for course in common if course.startswith("COR")]
    return [
        {"course": "FNCE101", "instructor": "CHIRAPHOL NEW CHIYACHANTANA", "rank": 21, "seats": 16, "sections": 12, "course_open": 40, "prof_other_open": 8, "same_term": True, "r1": r1, "previous": previous},
        {"course": "FNCE101", "instructor": "CHIRAPHOL NEW CHIYACHANTANA", "rank": 21, "seats": 16, "sections": 12, "course_open": 40, "prof_other_open": 8, "same_term": False, "r1": r1, "previous": previous},
        {"course": "FNCE101", "instructor": "CHIRAPHOL NEW CHIYACHANTANA", "rank": 11, "seats": 40, "sections": 12, "course_open": 200, "prof_other_open": 40},
        {"course": core[0], "instructor": None, "rank": 11, "seats": 30, "sections": 5, "course_open": 150},
        {"course": common[0], "instructor": "NOBODY NEW", "rank": 23, "seats": 1, "sections": 3, "course_open": 2, "same_term": True, "r1": r1, "previous": {"filled": 1, "price": 33.0, "min": 33.0, "median": 38.0}},
        {"course": common[1], "instructor": None, "rank": 32, "seats": 2, "sections": 10, "course_open": 12, "prof_other_open": 3, "same_term": True, "r1": r1},
        {"course": common[2], "instructor": None, "rank": 61, "seats": 5, "sections": 8, "course_open": 20, "same_term": False, "r1": r1, "previous": {"filled": 0, "price": None, "min": None, "median": None}},
        {"course": "PSYC110", "instructor": None, "rank": 12, "seats": 30, "sections": 1, "course_open": 30, "same_term": True, "r1": r1, "previous": {"filled": 0, "price": None, "min": 10.03, "median": 19.02}},
        {"course": "PSYC110", "instructor": None, "rank": 12, "seats": 30, "sections": 1, "course_open": 30, "same_term": False},
        {"course": common[3], "instructor": None, "rank": 72, "seats": 0, "sections": 4, "course_open": 3, "same_term": False},
    ]


def build() -> None:
    """Fit on all published terms and write every app data file."""
    frame = io.load_all()
    table = features.build_features(frame)
    spec = model.PRODUCTION
    last_term = int(table["tidx"].max())
    targets = (last_term + 1, last_term + 2)

    if WEB_DATA.exists():
        shutil.rmtree(WEB_DATA)
    WEB_DATA.mkdir(parents=True)

    print("replaying terms for the simulator", flush=True)
    oos = model.walk_forward(table, spec)
    replay_terms = list(range(bench.EVAL_TERMS[0], last_term + 1))
    replayed = bench.replay(table, spec, replay_terms, oos)
    blind_oos = model.walk_forward_blind(table, spec)
    blind_replayed = bench.replay(table, spec, replay_terms, blind_oos)
    for term, rows in replayed.groupby("tidx"):
        _dump(WEB_DATA / "replay" / f"{int(term)}.json", replay_payload(rows))

    # Round 1 Window 2 last ran in 2023-24, so its error comes from that term.
    earlier = bench.replay(table, spec, [3], oos)
    earlier_blind = bench.replay(table, spec, [3], blind_oos)
    said = said_rows(replayed)
    for bucket, payload in comparable_rows(pd.concat([replayed, earlier[earlier["bucket"] == "R1W2"]])).items():
        _dump(WEB_DATA / "comparables" / f"{bucket.replace(' ', '-')}.json", payload)

    print("fitting the production model", flush=True)
    fitted = model.fit(table, spec)
    fitted["blind"] = model.fit_blind(table, spec)
    calibration = model.fit_calibration(oos, spec)
    calibration_blind = model.fit_calibration(blind_oos, spec)
    frame["sealed_hidden"] = False
    frame["tidx"] = frame["tidx"].astype(float)
    frame = frame[frame["tidx"].notna()].copy()
    frame["tidx"] = frame["tidx"].astype(int)

    prof_tables = {}
    departments = {target: department_history(table, target) for target in targets}
    for target in targets:
        terms = features.prior_terms(table["tidx"], target)
        past = table[table["tidx"].isin(terms)]
        prof_tables[target] = {
            instructor: {group: value for group, value in entries.items()}
            for instructor, entries in past.groupby(["instructor", "window_group"])["log_clearing"].mean().dropna().unstack(level=0).to_dict().items()
        }
        prof_tables[target] = {instructor: {group: value for group, value in entries.items() if value == value} for instructor, entries in prof_tables[target].items()}

    courses = []
    size = 0
    rows_by_course = dict(tuple(table.groupby("course")))
    for course, course_rows in rows_by_course.items():
        latest = course_rows[course_rows["tidx"] == course_rows["tidx"].max()]
        instructors = sorted(course_rows["instructor"].dropna().unique().tolist())
        entry = {
            "code": course,
            "title": latest["title"].iloc[0],
            "school": latest["course_school"].iloc[0],
            "sections": int(latest["section"].nunique()),
            "instructors": len(instructors),
            "core": course.startswith("COR"),
            "t1": bool((course_rows["t2"] == 0).any()),
            "t2": bool((course_rows["t2"] == 1).any()),
        }
        courses.append(entry)
        payload = {
            "profile": entry,
            "instructors": instructors,
            "history": course_history(frame, course),
            "said": said.get(course, []),
            "targets": {
                str(target): {
                    "lookups": _round(course_lookups(course_rows, table, target, departments[target])),
                    "defaults": _round(default_inputs(course_rows, target)),
                    "prof": _round({name: prof_tables[target].get(name, {}) for name in instructors}),
                }
                for target in targets
            },
        }
        size += _dump(WEB_DATA / "courses" / f"{course}.json", payload)

    summary = json.loads((io.REPORT_DIR / "benchmarks.json").read_text())
    sealed_summary = json.loads((io.REPORT_DIR / "sealed_result.json").read_text())
    bundle = {
        "meta": {
            "trainedThrough": bench.term_name(last_term),
            "targets": {str(target): bench.term_name(target) for target in targets},
            "replayTerms": {str(term): bench.term_name(term) for term in range(bench.EVAL_TERMS[0], last_term + 1)},
            "termNames": {str(term): bench.term_name(term) for term in range(last_term + 3)},
            "levels": model.LEVELS.size,
            "floor": model.FLOOR,
            "popularMedian": features.POPULAR_MEDIAN,
            "ridgeBlend": 1.0 - spec.gbm_blend,
            "fillTrees": spec.fill_trees,
            "quantileLevels": list(model.QUANTILE_LEVELS),
            "tailStretch": model.TAIL_STRETCH,
            "windowGroups": features.WINDOW_GROUPS,
            "chanceError": chance_error(pd.concat([replayed, earlier[earlier["bucket"] == "R1W2"]])),
            "chanceErrorBlind": chance_error(pd.concat([blind_replayed, earlier_blind[earlier_blind["bucket"] == "R1W2"]])),
        },
        "calibration": export_calibration(calibration),
        "calibrationBlind": export_calibration(calibration_blind),
        "courses": courses,
        "benchmarks": summary,
        "sealed": sealed_summary,
    }
    # Model numbers must stay exact: a blank input is filled with a median, which
    # can sit exactly on a tree's threshold, so any rounding can flip the branch.
    models = {"r1": export_family(fitted["r1"]), "later": export_family(fitted["later"]), "blind": export_family(fitted["blind"])}
    # The models load when the first Result page opens, so the core bundle stays small.
    model_size = _dump(WEB_DATA / "models.json", _round(models, None))
    bundle["meta"], bundle["calibration"] = _round(bundle["meta"]), _round(bundle["calibration"], 10)
    bundle["calibrationBlind"] = _round(bundle["calibrationBlind"], 10)
    bundle["benchmarks"], bundle["sealed"] = _round(bundle["benchmarks"]), _round(bundle["sealed"])
    core = _dump(WEB_DATA / "bundle.json", bundle)
    print(f"core bundle {core / 1e6:.2f} MB; models {model_size / 1e6:.2f} MB; course files {size / 1e6:.2f} MB across {len(courses)} courses", flush=True)

    scenarios = []
    target = targets[0]
    for scenario in parity_scenarios(table, target):
        lookups = json.loads((WEB_DATA / "courses" / f"{scenario['course']}.json").read_text())["targets"][str(target)]
        row = scenario_features(scenario, lookups["lookups"], target, lookups["prof"])
        frame_row = pd.DataFrame([row])
        blind = row.pop("blind")
        calibration_rows = calibration_blind if blind else calibration
        predicted = model.predict({"r1": fitted["r1"], "later": fitted["blind"] if blind else fitted["later"]}, frame_row, spec)
        rows = frame_row.join(predicted)
        rows["bucket"] = row["bucket"]
        rows["p_fill"] = model.apply_platt(calibration_rows, rows)
        rows["segment"] = model.segment_of(rows)
        rows.attrs["calibration"] = calibration_rows
        rows.attrs["shortest"] = spec.shortest_range
        rows.attrs["middle_min"] = spec.middle_min
        results = {
            "p_fill": float(rows["p_fill"].iloc[0]),
            "chance": {str(bid): float(model.win_chance(rows, np.array([float(bid)]))[0]) for bid in BID_GRID},
            "bid": {str(target): float(model.bid_for_chance(rows, target)[0]) for target in CHANCES},
            "min": float(model.typical(rows, "min")[0]),
            "median": float(model.typical(rows, "median")[0]),
            "min_range": [float(item[0]) for item in model.price_range(rows, "min", 0.80)],
            "median_range": [float(item[0]) for item in model.price_range(rows, "median", 0.80)],
        }
        scenarios.append({"scenario": scenario, "target": target, "expected": results})
    PARITY_PATH.parent.mkdir(parents=True, exist_ok=True)
    PARITY_PATH.write_text(json.dumps(_round(scenarios, 8), indent=4))


if __name__ == "__main__":
    build()
