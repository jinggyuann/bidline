"""Build one feature row per section-window from the clean table.

Every feature must be visible to a student when that window opens. That allows
results from earlier terms, results from earlier windows of the same term, and
the seats on offer in the current window. It never allows the current window's
own results. `tests/test_features.py` enforces this by scrambling future
outcomes and checking that nothing changes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

R1W1_RANK = 11
HISTORY_TERMS = 3
LOG_FLOOR = np.log(10.0)
POPULAR_MEDIAN = 40.0
LEFTOVER_RANKS = (21, 22, 23)
LEFTOVER_MIN_SEATS = 2
LEFTOVER_SHRINK = 4.0

WINDOW_GROUPS = [
    "R1 W2+",
    "R1A W1",
    "R1A W2",
    "R1A W3",
    "R1B W1",
    "R1B W2",
    "R2 W1",
    "R2 W2+",
    "R2A",
]


def prior_terms(tidx_values: pd.Series, tidx: int) -> list[int]:
    """Return up to the last three earlier terms of the same type."""
    same_type = sorted({int(t) for t in tidx_values.dropna() if t < tidx and (int(t) - tidx) % 2 == 0})
    return same_type[-HISTORY_TERMS:]


def opposite_terms(tidx_values: pd.Series, tidx: int) -> list[int]:
    """Return up to the last three earlier terms of the other type."""
    other_type = sorted({int(t) for t in tidx_values.dropna() if t < tidx and (int(t) - tidx) % 2 == 1})
    return other_type[-HISTORY_TERMS:]


def _with_price_logs(rows: pd.DataFrame) -> pd.DataFrame:
    """Add log prices, blank where the window has no such price."""
    rows = rows.copy()
    rows["filled"] = (~rows["undersubscribed"]).astype(float)
    rows["log_clearing"] = np.log(rows["price_needed"].where(~rows["undersubscribed"]))
    rows["log_min"] = np.log(rows["min_bid"])
    rows["log_median"] = np.log(rows["median_bid"])
    return rows


def _history_table(rows: pd.DataFrame, keys: list[str], prefix: str) -> pd.DataFrame:
    """Average past outcomes by key, per target term, from strictly earlier terms."""
    measures = {
        f"{prefix}_log_clearing": ("log_clearing", "mean"),
        f"{prefix}_log_min": ("log_min", "mean"),
        f"{prefix}_log_median": ("log_median", "mean"),
        f"{prefix}_fill": ("filled", "mean"),
        f"{prefix}_n": ("filled", "size"),
    }
    tables = []
    for tidx in sorted(rows["tidx"].unique()):
        terms = prior_terms(rows["tidx"], tidx)
        if not terms:
            continue
        past = rows[rows["tidx"].isin(terms)]
        table = past.groupby(keys, dropna=False).agg(**measures).reset_index()
        table["tidx"] = tidx
        tables.append(table)
    columns = keys + ["tidx"] + list(measures)
    if not tables:
        return pd.DataFrame(columns=columns)
    return pd.concat(tables, ignore_index=True)[columns]


def _mean_history(rows: pd.DataFrame, keys: list[str], name: str, picker) -> pd.DataFrame:
    """Average past log medians by key, per target term, from `picker`'s terms."""
    tables = []
    for tidx in sorted(rows["tidx"].unique()):
        terms = picker(rows["tidx"], tidx)
        if not terms:
            continue
        table = rows[rows["tidx"].isin(terms)].groupby(keys, dropna=False)["log_median"].mean().rename(name).reset_index()
        table["tidx"] = tidx
        tables.append(table)
    if not tables:
        return pd.DataFrame(columns=keys + ["tidx", name])
    return pd.concat(tables, ignore_index=True)


def course_group(course: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Department and level of a course code: PSYC110 is PSYC and 1."""
    return course.str.extract(r"^([A-Z]+)")[0], course.str.extract(r"(\d)")[0].fillna("0")


def _r1_section_results(rows: pd.DataFrame) -> pd.DataFrame:
    """Summarise each section's Round 1 Window 1 and its course and prof context."""
    r1 = rows[rows["window_rank"] == R1W1_RANK].copy()
    r1["r1_median"] = r1["median_bid"].fillna(10.0)
    r1["r1_min"] = r1["min_bid"].fillna(10.0)
    r1["r1_left_share"] = (r1["after_vacancy"].clip(lower=0) / r1["seats"]).clip(0, 1)
    keep = r1[["tidx", "course", "section", "instructor", "seats", "after_vacancy", "r1_median", "r1_min", "r1_left_share"]]
    keep = keep.rename(columns={"seats": "r1_seats", "after_vacancy": "r1_after"})
    course = keep.groupby(["tidx", "course"]).agg(
        course_r1_hot=("r1_median", "max"),
        course_r1_seats=("r1_seats", "sum"),
        course_r1_after=("r1_after", "sum"),
    )
    course["course_r1_left_share"] = (course["course_r1_after"].clip(lower=0) / course["course_r1_seats"]).clip(0, 1)
    prof = keep.groupby(["tidx", "instructor"], dropna=True)["r1_median"].max().rename("prof_r1_hot")
    keep = keep.join(course[["course_r1_hot", "course_r1_left_share"]], on=["tidx", "course"])
    keep = keep.join(prof, on=["tidx", "instructor"])
    return keep.drop(columns=["instructor", "r1_after"])


def _market_mood(rows: pd.DataFrame) -> pd.DataFrame:
    """Measure how each term's Round 1 Window 1 moved against its own history.

    This is the bid-data proxy for market mood: the typical change in R1W1
    median for the same course and prof against the last same-type term. A
    term's own value is only usable after its R1W1 results are published.
    """
    r1 = rows[rows["window_rank"] == R1W1_RANK].copy()
    r1["log_median"] = np.log(r1["median_bid"].fillna(10.0))
    cell = r1.groupby(["tidx", "course", "instructor"])["log_median"].mean().reset_index()
    moods = {}
    for tidx in sorted(cell["tidx"].unique()):
        now = cell[cell["tidx"] == tidx]
        before = cell[cell["tidx"] == tidx - 2]
        joined = now.merge(before, on=["course", "instructor"], suffixes=("", "_before"))
        moods[tidx] = float((joined["log_median"] - joined["log_median_before"]).median()) if len(joined) else 0.0
    return pd.DataFrame({"tidx": list(moods), "mood_this_term": list(moods.values())})


def _r1_anchor(rows: pd.DataFrame) -> pd.DataFrame:
    """Last same-type R1W1 result for each section's prof, with fallbacks."""
    r1 = rows[rows["window_rank"] == R1W1_RANK].copy()
    r1["median_value"] = r1["median_bid"].fillna(10.0)
    r1["min_value"] = r1["min_bid"].fillna(10.0)
    parts = []
    for tidx in sorted(rows["tidx"].unique()):
        target = rows[rows["tidx"] == tidx][["tidx", "course", "instructor"]].drop_duplicates()
        terms = prior_terms(rows["tidx"], tidx)
        past = r1[r1["tidx"].isin(terms)]
        all_past = r1[r1["tidx"] < tidx]
        if past.empty:
            target = target.assign(anchor_median=np.nan, anchor_min=np.nan, anchor_prof_median=np.nan, anchor_level=3)
            parts.append(target)
            continue
        by_pair = past[past["tidx"] == past.groupby(["course", "instructor"])["tidx"].transform("max")]
        pair = by_pair.groupby(["course", "instructor"])[["median_value", "min_value"]].mean()
        latest = past[past["tidx"] == past.groupby("course")["tidx"].transform("max")]
        course = latest.groupby("course")[["median_value", "min_value"]].mean()
        prof = all_past.groupby("instructor")["median_value"].mean().rename("anchor_prof_median")
        merged = target.join(pair.add_prefix("pair_"), on=["course", "instructor"])
        merged = merged.join(course.add_prefix("course_"), on="course").join(prof, on="instructor")
        merged["anchor_median"] = merged["pair_median_value"].fillna(merged["course_median_value"])
        merged["anchor_min"] = merged["pair_min_value"].fillna(merged["course_min_value"])
        merged["anchor_level"] = np.select(
            [merged["pair_median_value"].notna(), merged["course_median_value"].notna()], [0, 1], default=2
        )
        parts.append(merged[["tidx", "course", "instructor", "anchor_median", "anchor_min", "anchor_prof_median", "anchor_level"]])
    return pd.concat(parts, ignore_index=True)


def _previous_window(rows: pd.DataFrame) -> pd.DataFrame:
    """Add this section's and this course's most recent earlier window."""
    rows = rows.sort_values(["tidx", "course", "section", "window_rank"]).copy()
    section = rows.groupby(["tidx", "course", "section"])
    rows["prev_had_seats"] = section["window_rank"].shift(1).notna().astype(float)
    rows["prev_filled"] = section["filled"].shift(1)
    rows["prev_log_clearing"] = section["log_clearing"].shift(1)
    rows["prev_log_min"] = section["log_min"].shift(1)
    rows["prev_log_median"] = section["log_median"].shift(1)
    rows["prev_gap"] = (rows["prev_log_median"] - rows["prev_log_min"]).clip(lower=0)

    course = (
        rows.groupby(["tidx", "course", "window_rank"])
        .agg(course_prev_unfilled=("filled", lambda values: 1.0 - values.mean()), course_prev_top=("log_clearing", "max"))
        .reset_index()
        .sort_values(["tidx", "course", "window_rank"])
    )
    grouped = course.groupby(["tidx", "course"])
    course["course_prev_unfilled"] = grouped["course_prev_unfilled"].shift(1)
    course["course_prev_top"] = grouped["course_prev_top"].shift(1)
    return rows.merge(course, on=["tidx", "course", "window_rank"], how="left")


def _seats_at_open(frame: pd.DataFrame) -> pd.DataFrame:
    """Estimate the seats a student can see when each window opens.

    `seats` (Before Process Vacancy) is measured at processing, so it includes
    seats dropped during the window, which nobody can see in advance. The
    visible count is what the previous window left plus any newly released
    quota. A section's first listed window has no earlier state, so it uses
    `seats`. Freshmen and Exchange rows only supply the seat count here; their
    bids are never used.
    """
    rows = frame[frame["regular_term"] & ~frame["flag_capacity_outlier"]].copy()
    rows = rows.sort_values(["tidx", "course", "section", "window_rank"])
    section = rows.groupby(["tidx", "course", "section"])
    previous_after = section["after_vacancy"].shift(1)
    released = (rows["opening_vacancy"] - section["opening_vacancy"].shift(1)).clip(lower=0).fillna(0)
    visible = previous_after.clip(lower=0) + released
    rows["open_seats"] = visible.where(previous_after.notna(), rows["seats"].clip(lower=0))
    return rows[["tidx", "course", "section", "window_rank", "open_seats"]]


def _exchange_signal(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarise each section's Exchange windows, published before Round 2."""
    rows = frame[(frame["window_kind"] == "exchange") & frame["regular_term"]].copy()
    rows["tidx"] = rows["tidx"].astype(int)
    return (
        rows.groupby(["tidx", "course", "section"])
        .agg(exchange_top=("min_bid", "max"), exchange_any=("had_bids", "max"))
        .reset_index()
    )


def _remaining_demand(frame: pd.DataFrame) -> pd.DataFrame:
    """Share of a course's capacity not yet taken after the previous window."""
    rows = frame[frame["regular_term"] & ~frame["flag_capacity_outlier"]].copy()
    rows["tidx"] = rows["tidx"].astype(int)
    course = (
        rows.groupby(["tidx", "course", "window_rank"])
        .agg(capacity_total=("capacity", "sum"), enrolled_total=("enrolled", "sum"))
        .reset_index()
        .sort_values(["tidx", "course", "window_rank"])
    )
    previous = course.groupby(["tidx", "course"])["enrolled_total"].shift(1)
    course["pool_left_share"] = ((course["capacity_total"] - previous) / course["capacity_total"].clip(lower=1)).clip(0, 1)
    return course[["tidx", "course", "window_rank", "pool_left_share"]]


def leftover_summary(past: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarise how Round 1A windows with 2+ seats went, by course and prof.

    Returns the course's own record and each prof's, pulled towards the course
    in proportion to how few such windows the prof has had.
    """
    early = past[past["window_rank"].isin(LEFTOVER_RANKS) & (past["open_seats"] >= LEFTOVER_MIN_SEATS)]
    course = early.groupby("course").agg(h_left_fill=("filled", "mean"), h_left_log_clearing=("log_clearing", "mean"))
    pair = early.groupby(["course", "instructor"]).agg(
        windows=("filled", "size"), sold=("filled", "sum"), total=("log_clearing", "sum")
    ).reset_index()
    pair = pair.join(course.add_prefix("course_"), on="course")
    pair["h_left_fill"] = (pair["sold"] + LEFTOVER_SHRINK * pair["course_h_left_fill"]) / (pair["windows"] + LEFTOVER_SHRINK)
    pair["h_left_log_clearing"] = (pair["total"] + LEFTOVER_SHRINK * pair["course_h_left_log_clearing"]) / (pair["sold"] + LEFTOVER_SHRINK)
    return course, pair.set_index(["course", "instructor"])[["h_left_fill", "h_left_log_clearing"]]


def _leftover_record(table: pd.DataFrame) -> pd.DataFrame:
    """Each prof's record on leftover seats, from strictly earlier terms."""
    columns = ["h_left_fill", "h_left_log_clearing"]
    parts = []
    for tidx in sorted(table["tidx"].unique()):
        target = table.loc[table["tidx"] == tidx, ["tidx", "course", "instructor"]].drop_duplicates()
        course, pair = leftover_summary(table[table["tidx"] < tidx])
        merged = target.join(pair, on=["course", "instructor"]).join(course.add_prefix("course_"), on="course")
        for column in columns:
            merged[column] = merged[column].fillna(merged[f"course_{column}"])
        parts.append(merged[["tidx", "course", "instructor"] + columns])
    return pd.concat(parts, ignore_index=True)


def build_features(frame: pd.DataFrame, use_processed_seats: bool = False) -> pd.DataFrame:
    """Return the modelling table, one row per biddable section-window.

    `use_processed_seats` swaps in Before Process Vacancy, which a student can't
    see in advance. It exists only so benchmarks can measure that optimism.
    """
    rows = _with_price_logs(frame[frame["in_model"]])
    rows["tidx"] = rows["tidx"].astype(int)

    table = _previous_window(rows)
    table = table.merge(_seats_at_open(frame), on=["tidx", "course", "section", "window_rank"], how="left")
    if use_processed_seats:
        table["open_seats"] = table["seats"]
    table["zero_at_open"] = (table["open_seats"] <= 0).astype(float)
    # A zero-seat section can still be bid for if a seat returns, so the count
    # is floored at one for the log terms and the zero is kept as its own flag.
    table["open_seats"] = table["open_seats"].clip(lower=1)

    window = table.groupby(["tidx", "course", "window_rank"])["open_seats"].transform("sum")
    prof_course = table.groupby(["tidx", "course", "window_rank", "instructor"], dropna=False)["open_seats"].transform("sum")
    table["course_open"] = window
    table["prof_other_open"] = (prof_course - table["open_seats"]).clip(lower=0)
    table["seat_share"] = table["open_seats"] / window.clip(lower=1)
    table["log_seats"] = np.log(table["open_seats"])
    table["one_seat"] = (table["open_seats"] == 1).astype(float)
    table["two_seats"] = (table["open_seats"] == 2).astype(float)
    table["few_seats"] = table["open_seats"].between(3, 4).astype(float)
    round_two = (table["window_rank"] >= 60).astype(float)
    table["one_seat_r2"] = table["one_seat"] * round_two
    table["two_seats_r2"] = table["two_seats"] * round_two
    table["core_module"] = table["course"].str.startswith("COR").astype(float)
    table["open_to_all"] = (table["window_rank"] >= 31).astype(float)
    table["core_before_open"] = table["core_module"] * (1.0 - table["open_to_all"])
    table["log_course_open"] = np.log1p(table["course_open"])
    table["log_prof_other_open"] = np.log1p(table["prof_other_open"])

    listed = frame[(frame["window_rank"] == R1W1_RANK) & frame["regular_term"]].copy()
    listed["tidx"] = listed["tidx"].astype(int)
    sections = listed.groupby(["tidx", "course"])["section"].nunique().rename("n_sections")
    table = table.join(sections, on=["tidx", "course"])
    fallback = table.groupby(["tidx", "course", "window_rank"])["section"].transform("nunique")
    table["log_sections"] = np.log(table["n_sections"].fillna(fallback))

    table = table.merge(_r1_section_results(rows), on=["tidx", "course", "section"], how="left")
    is_r1 = table["window_rank"] == R1W1_RANK
    r1_columns = ["r1_seats", "r1_median", "r1_min", "r1_left_share", "course_r1_hot", "course_r1_left_share", "prof_r1_hot"]
    table.loc[is_r1, r1_columns] = np.nan
    table["has_r1"] = table["r1_median"].notna().astype(float)
    table["log_r1_median"] = np.log(table["r1_median"])
    table["log_r1_min"] = np.log(table["r1_min"])
    table["prof_hot_gap"] = np.log(table["prof_r1_hot"]) - table["log_r1_median"]
    table["log_course_hot"] = np.log(table["course_r1_hot"])

    pair = _history_table(rows, ["course", "instructor", "window_group"], "h_pair")
    course = _history_table(rows, ["course", "window_group"], "h_course")
    table = table.merge(pair, on=["course", "instructor", "window_group", "tidx"], how="left")
    table = table.merge(course, on=["course", "window_group", "tidx"], how="left")
    table = table.merge(
        _history_table(rows, ["instructor", "window_group"], "h_prof")[["instructor", "window_group", "tidx", "h_prof_log_clearing"]],
        on=["instructor", "window_group", "tidx"],
        how="left",
    )
    # Colder starts: the other type of term, then the department at this level.
    table = table.merge(_mean_history(rows, ["course", "window_group"], "h_other_log_median", opposite_terms), on=["course", "window_group", "tidx"], how="left")
    table["dept"], table["level"] = course_group(table["course"])
    rows["dept"], rows["level"] = course_group(rows["course"])
    table = table.merge(_mean_history(rows, ["dept", "level", "window_group"], "h_dept_log_median", prior_terms), on=["dept", "level", "window_group", "tidx"], how="left")
    table["h_log_clearing"] = table["h_pair_log_clearing"].fillna(table["h_course_log_clearing"])
    table["h_log_min"] = table["h_pair_log_min"].fillna(table["h_course_log_min"])
    table["h_log_median"] = table["h_pair_log_median"].fillna(table["h_course_log_median"])
    table["h_fill"] = table["h_pair_fill"].fillna(table["h_course_fill"])
    table["h_missing"] = table["h_log_clearing"].isna().astype(float)
    table["h_gap"] = (table["h_log_median"] - table["h_log_min"]).clip(lower=0)

    table = table.merge(_r1_anchor(rows), on=["tidx", "course", "instructor"], how="left")
    table["log_anchor_median"] = np.log(table["anchor_median"])
    table["log_anchor_min"] = np.log(table["anchor_min"])
    table["anchor_gap"] = (table["log_anchor_median"] - table["log_anchor_min"]).clip(lower=0)
    # This term's R1W1 median where it is known, otherwise the latest prior one.
    table["popular"] = (table["r1_median"].fillna(table["anchor_median"]) >= POPULAR_MEDIAN).astype(float)
    table["popular_prior"] = (table["anchor_median"] >= POPULAR_MEDIAN).astype(float)
    table["seat_le3"] = (table["open_seats"] <= 3).astype(float)

    moods = _market_mood(rows)
    table = table.merge(moods, on="tidx", how="left")
    lagged = moods.assign(tidx=moods["tidx"] + 2).rename(columns={"mood_this_term": "mood_last_same_type"})
    table = table.merge(lagged, on="tidx", how="left")
    table.loc[is_r1.values, "mood_this_term"] = np.nan

    table = table.merge(_exchange_signal(frame), on=["tidx", "course", "section"], how="left")
    before_round_two = table["window_rank"] < 60
    table["exchange_log_top"] = np.log(table["exchange_top"]).where(~before_round_two)
    table["exchange_bid"] = table["exchange_any"].astype(float).where(~before_round_two)
    table = table.merge(_remaining_demand(frame), on=["tidx", "course", "window_rank"], how="left")

    table = table.merge(_leftover_record(table), on=["tidx", "course", "instructor"], how="left")
    table["anchor_x_seats"] = table["log_anchor_median"] * table["log_seats"]

    for group in WINDOW_GROUPS:
        table[f"group_{group}"] = (table["window_group"] == group).astype(float)
    return table.sort_values(["tidx", "window_rank", "course", "section"]).reset_index(drop=True)


LATER_NUMERIC = [
    "log_seats",
    "one_seat",
    "two_seats",
    "log_r1_median",
    "log_r1_min",
    "r1_left_share",
    "has_r1",
    "log_sections",
    "h_log_clearing",
    "h_log_min",
    "h_log_median",
    "h_fill",
    "h_missing",
    "log_course_open",
    "log_prof_other_open",
    "seat_share",
    "prev_had_seats",
    "prev_filled",
    "prev_log_clearing",
    "prev_log_min",
    "prev_log_median",
    "prev_gap",
    "few_seats",
    "one_seat_r2",
    "two_seats_r2",
    "zero_at_open",
    "core_module",
    "core_before_open",
    "h_gap",
    "h_other_log_median",
    "h_dept_log_median",
    "t2",
    "tidx",
] + [f"group_{group}" for group in WINDOW_GROUPS]

# This section's results from earlier windows of the same term. They exist only
# once a student enters them, so a second model leaves them out entirely.
SAME_TERM = [
    "has_r1",
    "log_r1_median",
    "log_r1_min",
    "r1_left_share",
    "prev_had_seats",
    "prev_filled",
    "prev_log_clearing",
    "prev_log_min",
    "prev_log_median",
    "prev_gap",
]

# Whole-course results of earlier windows. Tested: a model without them is under
# 1% worse, and no student can realistically enter them.
COURSE_WIDE = ["prof_hot_gap", "log_course_hot", "course_r1_left_share", "course_prev_unfilled", "course_prev_top"]

# What a section's earlier terms say about demand. With this term's results these
# add under 0.3%, so only the model without them uses them: reports/method_trials.md.
BLIND_EXTRA = ["h_left_fill", "h_left_log_clearing", "log_anchor_median", "log_anchor_min", "anchor_x_seats"]

# Tested in experiments. A candidate joins LATER_NUMERIC only if it earns it.
CANDIDATES = [
    "exchange_log_top",
    "exchange_bid",
    "pool_left_share",
    "h_prof_log_clearing",
] + BLIND_EXTRA

R1_NUMERIC = [
    "log_seats",
    "one_seat",
    "log_sections",
    "log_anchor_median",
    "log_anchor_min",
    "anchor_gap",
    "anchor_level",
    "h_log_clearing",
    "h_log_min",
    "h_log_median",
    "h_fill",
    "h_missing",
    "log_course_open",
    "seat_share",
    "core_module",
    "h_other_log_median",
    "h_dept_log_median",
    "t2",
    "tidx",
]
