"""Tests that features use only what a student can see when a window opens."""

import numpy as np
import pandas as pd
import pytest

from bossbid import features, io

RESULT_COLUMNS = [
    "after_vacancy",
    "enrolled",
    "min_bid",
    "median_bid",
    "had_bids",
    "seats_left",
    "undersubscribed",
    "price_needed",
]
KEYS = ["tidx", "window_rank", "course", "section"]


@pytest.fixture(scope="module")
def dev():
    if not io.DEV_PATH.exists():
        pytest.skip("clean data not built")
    return io.load_dev()


@pytest.fixture(scope="module")
def table(dev):
    return features.build_features(dev)


def scramble_results(frame, mask, seed=7):
    """Replace window results on the masked rows with different values."""
    changed = frame.copy()
    rng = np.random.default_rng(seed)
    count = int(mask.sum())
    prices = rng.uniform(11.0, 200.0, count).round(2)
    changed.loc[mask, "min_bid"] = prices
    changed.loc[mask, "median_bid"] = prices + 5.0
    changed.loc[mask, "had_bids"] = True
    changed.loc[mask, "after_vacancy"] = 0
    changed.loc[mask, "seats_left"] = False
    changed.loc[mask, "undersubscribed"] = False
    changed.loc[mask, "price_needed"] = (prices + 0.01).round(2)
    changed.loc[mask, "enrolled"] = 1
    return changed


def assert_same_features(before, after):
    columns = [c for c in features.LATER_NUMERIC + features.R1_NUMERIC + features.CANDIDATES if c in before.columns]
    left = before.sort_values(KEYS).reset_index(drop=True)[list(dict.fromkeys(columns))]
    right = after.sort_values(KEYS).reset_index(drop=True)[list(dict.fromkeys(columns))]
    pd.testing.assert_frame_equal(left, right, check_exact=False, rtol=1e-12, atol=1e-12)


def test_prior_terms_are_earlier_and_same_type():
    values = pd.Series([0, 1, 2, 3, 4, 5, 6, 7, 8])
    assert features.prior_terms(values, 8) == [2, 4, 6]
    assert features.prior_terms(values, 7) == [1, 3, 5]
    assert features.prior_terms(values, 2) == [0]
    assert features.prior_terms(values, 1) == []


def test_one_row_per_section_window(table):
    assert not table.duplicated(KEYS).any()


def test_every_modelled_row_is_present(dev, table):
    assert len(table) == int(dev["in_model"].sum())


def test_later_terms_cannot_change_earlier_features(dev):
    cutoff = 5
    base = features.build_features(dev)
    scrambled = scramble_results(dev, dev["tidx"] >= cutoff)
    after = features.build_features(scrambled)
    assert_same_features(base[base["tidx"] < cutoff], after[after["tidx"] < cutoff])


@pytest.mark.parametrize(
    ("tidx", "rank"),
    [(6, 11), (6, 21), (6, 23), (6, 31), (6, 61), (7, 21), (7, 71)],
)
def test_a_window_cannot_see_its_own_or_later_results(dev, tidx, rank):
    base = features.build_features(dev)
    mask = ((dev["tidx"] == tidx) & (dev["window_rank"] >= rank)) | (dev["tidx"] > tidx)
    scrambled = scramble_results(dev, mask)
    after = features.build_features(scrambled)
    pick = lambda t: t[(t["tidx"] == tidx) & (t["window_rank"] == rank)]
    assert len(pick(base)) > 0
    assert_same_features(pick(base), pick(after))


def test_a_window_can_see_earlier_windows(dev):
    base = features.build_features(dev)
    mask = (dev["tidx"] == 6) & (dev["window_rank"] == 11)
    after = features.build_features(scramble_results(dev, mask))
    later = lambda t: t[(t["tidx"] == 6) & (t["window_rank"] == 21)].sort_values(KEYS)["log_r1_median"].to_numpy()
    assert not np.allclose(later(base), later(after), equal_nan=True)


def test_r1w1_rows_hold_no_same_window_result(table):
    rows = table[table["window_rank"] == features.R1W1_RANK]
    assert rows["log_r1_median"].isna().all()
    assert rows["prev_filled"].isna().all()
    assert rows["mood_this_term"].isna().all()


def test_open_seats_ignore_this_windows_outcome(dev):
    base = features.build_features(dev)
    mask = (dev["tidx"] == 6) & (dev["window_rank"] == 21)
    changed = dev.copy()
    changed.loc[mask, "after_vacancy"] = 37
    after = features.build_features(changed)
    pick = lambda t: t[(t["tidx"] == 6) & (t["window_rank"] == 21)].sort_values(KEYS)["open_seats"].to_numpy()
    assert np.array_equal(pick(base), pick(after))


def test_open_seats_often_differ_from_processed_seats(table):
    later = table[table["window_rank"] > features.R1W1_RANK]
    assert (later["open_seats"] != later["seats"]).mean() > 0.2


def test_first_terms_have_no_history(table):
    first = table[table["tidx"] <= 1]
    assert first["h_log_clearing"].isna().all()
    assert (first["h_missing"] == 1).all()
    assert first["log_anchor_median"].isna().all()


def test_history_is_mostly_present_once_available(table):
    recent = table[table["tidx"] >= 4]
    assert recent["h_log_clearing"].notna().mean() > 0.5


def test_seat_share_is_a_proportion(table):
    assert table["seat_share"].between(0, 1).all()
    assert table["seat_share"].gt(0).all()


def test_each_row_has_one_window_group_or_is_r1w1(table):
    columns = [f"group_{group}" for group in features.WINDOW_GROUPS]
    totals = table[columns].sum(axis=1)
    assert (totals[table["window_rank"] == features.R1W1_RANK] == 0).all()
    assert (totals[table["window_rank"] != features.R1W1_RANK] == 1).all()


def test_opposite_terms_are_earlier_and_the_other_type():
    terms = pd.Series(range(9))
    assert features.opposite_terms(terms, 8) == [3, 5, 7]
    assert features.opposite_terms(terms, 1) == [0]
    assert features.opposite_terms(terms, 0) == []


def test_course_codes_split_into_department_and_level():
    dept, level = features.course_group(pd.Series(["PSYC110", "COR-COMM1304", "FNCE101"]))
    assert dept.tolist() == ["PSYC", "COR", "FNCE"]
    assert level.tolist() == ["1", "1", "1"]


def test_previous_window_gap_is_never_negative(table):
    assert (table["prev_gap"].dropna() >= 0).all()


def test_leftover_record_pulls_thin_records_towards_the_course(table):
    past = table[table["tidx"] < 7]
    course, pair = features.leftover_summary(past)
    early = past[past["window_rank"].isin(features.LEFTOVER_RANKS) & (past["open_seats"] >= features.LEFTOVER_MIN_SEATS)]
    rows = early[(early["course"] == "FNCE101") & (early["instructor"] == "CHIRAPHOL NEW CHIYACHANTANA")]
    share = course.loc["FNCE101", "h_left_fill"]
    expected = (rows["filled"].sum() + features.LEFTOVER_SHRINK * share) / (len(rows) + features.LEFTOVER_SHRINK)
    assert pair.loc[("FNCE101", "CHIRAPHOL NEW CHIYACHANTANA"), "h_left_fill"] == pytest.approx(expected)
    assert share < expected <= 1.0


def test_leftover_record_ignores_single_seats_and_other_rounds(table):
    past = table[table["tidx"] < 5]
    single = past[(past["window_rank"].isin(features.LEFTOVER_RANKS)) & (past["open_seats"] == 1)].head(1).copy()
    single["filled"] = 1.0 - single["filled"]
    later = past[past["window_rank"] >= 31].copy()
    later["filled"] = 1.0 - later["filled"]
    before, _ = features.leftover_summary(past)
    changed = pd.concat([past.drop(single.index.union(later.index)), single, later])
    after, _ = features.leftover_summary(changed)
    assert after["h_left_fill"].sort_index().equals(before["h_left_fill"].sort_index())


def test_a_prof_without_a_record_uses_the_course_record(table):
    rows = table[(table["tidx"] == 7) & table["instructor"].isna()].dropna(subset=["h_left_fill"])
    course, _ = features.leftover_summary(table[table["tidx"] < 7])
    assert len(rows)
    assert np.allclose(rows["h_left_fill"], rows["course"].map(course["h_left_fill"]))
