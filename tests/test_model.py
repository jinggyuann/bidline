"""Tests for the bid model's behaviour and honesty."""

import numpy as np
import pandas as pd
import pytest

from bossbid import bench, features, io, model


@pytest.fixture(scope="module")
def table():
    if not io.DEV_PATH.exists():
        pytest.skip("clean data not built")
    return features.build_features(io.load_dev())


@pytest.fixture(scope="module")
def oos(table):
    return model.walk_forward(table, model.Spec())


@pytest.fixture(scope="module")
def scored(oos):
    return model.score_term(oos, 7, model.Spec())


@pytest.mark.parametrize(
    ("tidx", "name"),
    [(0, "2022-23 T1"), (7, "2025-26 T2"), (9, "2026-27 T2"), (10, "2027-28 T1")],
)
def test_term_names_extend_to_future_terms(tidx, name):
    assert bench.term_name(tidx) == name


def test_walk_forward_starts_after_the_first_terms(oos):
    assert oos["tidx"].min() == model.FIRST_OOS_TERM


def test_a_term_is_predicted_without_seeing_itself(table):
    term = 6
    spec = model.Spec()
    rows = table[table["tidx"] == term]
    earlier = model.predict(model.fit(table[table["tidx"] < term], spec), rows, spec)
    altered = table.copy()
    later = altered["tidx"] >= term
    altered.loc[later, "filled"] = 1.0 - altered.loc[later, "filled"]
    altered.loc[later, "log_clearing"] = 6.0
    altered.loc[later, "log_median"] = 6.0
    altered.loc[later, "log_min"] = 5.0
    changed = model.predict(model.fit(altered[altered["tidx"] < term], spec), rows, spec)
    pd.testing.assert_frame_equal(earlier, changed)


def test_calibration_ignores_the_term_being_scored(oos):
    spec = model.Spec()
    base = model.score_term(oos, 7, spec)
    altered = oos.copy()
    in_term = altered["tidx"] == 7
    altered.loc[in_term, "filled"] = 1.0
    altered.loc[in_term, "log_clearing"] = 6.0
    changed = model.score_term(altered, 7, spec)
    np.testing.assert_array_equal(base["p_fill"].to_numpy(), changed["p_fill"].to_numpy())


def test_chance_never_falls_as_the_bid_rises(scored):
    sample = scored.head(300)
    sample.attrs["calibration"] = scored.attrs["calibration"]
    previous = np.zeros(len(sample))
    for bid in (10.0, 15.0, 25.0, 40.0, 70.0, 120.0, 250.0):
        chance = model.win_chance(sample, np.full(len(sample), bid))
        assert (chance >= previous - 1e-9).all()
        previous = chance


def test_chance_stays_between_zero_and_one(scored):
    chance = model.win_chance(scored, np.full(len(scored), 40.0))
    assert ((chance >= 0.0) & (chance <= 1.0)).all()


def test_bids_rise_with_the_target(scored):
    low = model.bid_for_chance(scored, 0.6)
    high = model.bid_for_chance(scored, 0.9)
    assert (high >= low).all()


def test_bids_are_legal(scored):
    bids = model.bid_for_chance(scored, 0.8)
    assert (bids >= model.FLOOR).all()
    assert np.allclose(bids * 100.0, np.round(bids * 100.0))


def test_a_bid_delivers_its_rated_chance(scored):
    contested = scored[scored["p_fill"] >= 0.5].copy()
    contested.attrs["calibration"] = scored.attrs["calibration"]
    bids = model.bid_for_chance(contested, 0.9)
    chance = model.win_chance(contested, bids)
    assert (chance >= 0.89).mean() > 0.95


def test_predicted_min_never_exceeds_median(scored):
    assert (scored["mu_min"] <= scored["mu_median"] + 1e-12).all()
    assert (model.typical(scored, "min") <= model.typical(scored, "median") + 1e-9).all()


def test_ranges_are_ordered_and_nest(scored):
    low_80, high_80 = model.price_range(scored, "median", 0.80)
    low_95, high_95 = model.price_range(scored, "median", 0.95)
    assert (low_80 <= high_80).all()
    assert (low_95 <= low_80 + 1e-9).all()
    assert (high_95 >= high_80 - 1e-9).all()


def test_shortest_ranges_are_never_wider(scored):
    rows = scored.copy()
    rows.attrs.update(scored.attrs)
    rows.attrs["shortest"] = False
    low, high = model.price_range(rows, "min", 0.80)
    rows.attrs["shortest"] = True
    short_low, short_high = model.price_range(rows, "min", 0.80)
    assert ((short_high - short_low) <= (high - low) + 1e-9).all()
    assert ((short_high - short_low) < (high - low) - 0.01).mean() > 0.5
    assert (short_low >= model.FLOOR).all()


def test_more_seats_means_no_higher_fill_chance_on_average(scored):
    later = scored[scored["window_rank"] > features.R1W1_RANK]
    few = later[later["open_seats"] == 1]["p_fill"].mean()
    many = later[later["open_seats"] >= 8]["p_fill"].mean()
    assert few > many


def test_seven_settings_stay_near_their_promise(oos):
    """A guard against calibration silently breaking."""
    spec = model.Spec()
    rows = model.score_term(oos, 7, spec)
    contested = rows[rows["p_fill"] >= 0.5].copy()
    contested.attrs["calibration"] = rows.attrs["calibration"]
    for target in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95):
        bids = model.bid_for_chance(contested, target)
        won = (bids >= contested["price_needed"].to_numpy() - 1e-9).mean()
        assert abs(won - target) < 0.12


def test_freshmen_never_enter_the_model(table):
    assert not table["window"].str.contains("Freshmen").any()
    assert not table["window"].str.contains("Exchange").any()


def test_sealed_term_stays_out_of_development_tables(table):
    assert table["tidx"].max() == 7


def test_blind_family_uses_nothing_from_this_term(table):
    spec = model.Spec()
    fitted = model.fit_blind(table[table["tidx"] < 6], spec)
    assert not set(fitted["prep"]["columns"]) & set(features.SAME_TERM)
    rows = model.without_results(table[(table["tidx"] == 6) & (table["window_rank"] > features.R1W1_RANK)])
    before = model.predict_family(fitted, rows, spec)
    altered = rows.copy()
    altered[features.SAME_TERM] = 1.0
    pd.testing.assert_frame_equal(before, model.predict_family(fitted, altered, spec))


def test_blind_popularity_rests_on_earlier_terms(table):
    assert (model.without_results(table)["popular"] == table["popular_prior"]).all()


def test_quantile_bands_give_each_section_a_positive_spread(table):
    spec = model.Spec(quantile_width=True)
    train = table[(table["tidx"] < 2) & (table["window_rank"] > features.R1W1_RANK)]
    family = model.fit_family(train, features.LATER_NUMERIC, spec)
    rows = table[(table["tidx"] == 2) & (table["window_rank"] > features.R1W1_RANK)]
    predicted = model.predict_family(family, rows, spec)
    assert (predicted["sig_median"] >= model.BAND_LOWEST).all()
    assert predicted["sig_min"].nunique() > 10


def test_middle_min_never_passes_the_median(oos):
    spec = model.Spec(middle_min=True)
    rows = model.score_term(oos, 7, spec)
    assert (model.typical(rows, "min") <= model.typical(rows, "median") + 1e-9).all()
    assert (model.typical(rows, "min") >= model.FLOOR).all()


def test_only_the_model_without_this_terms_results_uses_earlier_demand(table):
    spec = model.with_spec(model.PRODUCTION, gbm_blend=0.0, price_blend=0.0, deep_prices=False, quantile_width=False)
    train = table[table["tidx"] < 4]
    later = model.fit(train, spec)["later"]["prep"]["columns"]
    blind = model.fit_blind(train, spec)["prep"]["columns"]
    for column in features.BLIND_EXTRA:
        assert column in blind
        assert column not in later
    assert not set(blind) & set(features.SAME_TERM)


@pytest.fixture(scope="module")
def production_rows(table):
    """Terms 3 and 4 predicted by the production settings from earlier terms, with term 4 scored."""
    spec = model.PRODUCTION
    later = table[table["window_rank"] > features.R1W1_RANK]
    parts, family = [], None
    for term in (3, 4):
        family = model.fit_family(later[later["tidx"] < term], features.LATER_NUMERIC + list(spec.add), spec)
        rows = later[later["tidx"] == term]
        parts.append(rows.join(model.predict_family(family, rows, spec)))
    frame = pd.concat(parts)
    frame["bucket"] = model.bucket_of(frame["window_rank"])
    return family, model.score_term(frame, 4, spec)


def test_price_levels_rise_and_the_min_stays_under_the_median(production_rows):
    _, rows = production_rows
    median = rows[model.level_columns("median")].to_numpy()
    low = rows[model.level_columns("min")].to_numpy()
    assert (np.diff(median, axis=1) >= 0).all()
    assert (np.diff(low, axis=1) >= 0).all()
    assert (low <= median + 1e-12).all()
    assert (model.typical(rows, "min") <= model.typical(rows, "median") + 1e-9).all()


def test_level_ranges_nest_and_hold_near_their_promise(production_rows):
    _, rows = production_rows
    bids = rows[rows["had_bids"].astype(bool)].copy()
    bids.attrs.update(rows.attrs)
    for name, column in (("min", "min_bid"), ("median", "median_bid")):
        low_80, high_80 = model.price_range(bids, name, 0.80)
        low_95, high_95 = model.price_range(bids, name, 0.95)
        assert (low_80 >= model.FLOOR).all()
        assert (low_95 <= low_80 + 1e-9).all()
        assert (high_95 >= high_80 - 1e-9).all()
        actual = bids[column].to_numpy()
        held = ((actual >= low_80 - 1e-9) & (actual <= high_80 + 1e-9)).mean()
        assert 0.72 < held < 0.90


def test_calibrated_quantiles_never_fall_with_the_level(production_rows):
    _, rows = production_rows
    for name in model.PRICES:
        curve = model.quantiles(rows, name, np.linspace(0.0, 1.0, 21))
        assert (np.diff(curve, axis=1) >= -1e-9).all()
        assert (curve >= model.FLOOR).all()


def test_exported_trees_give_the_fitted_models_answers(production_rows, table):
    """The browser runs the exported arrays, so they must reproduce each library's own answer."""
    from bossbid import export

    family, _ = production_rows
    rows = table[(table["tidx"] == 4) & (table["window_rank"] > features.R1W1_RANK)].head(400)
    matrix = model.design(family["prep"], rows)
    payload = export.export_family(family)
    cuts = payload["cuts"]
    for name in model.PRICES:
        for fitted, packed in zip(family["levels"][name], payload["levels"][name]):
            assert np.allclose(export.tree_sum(packed, matrix, cuts), fitted.predict(matrix), atol=1e-6)
    assert np.allclose(export.tree_sum(payload["fill_trees"], matrix, cuts), family["fill_trees"].decision_function(matrix), atol=1e-6)
    assert np.allclose(export.tree_sum(payload["booster"], matrix, cuts), family["booster"].predict(matrix), atol=1e-6)


def test_tree_fill_chance_is_blended_with_the_logistic_one(production_rows, table):
    family, rows = production_rows
    assert "fill_trees" in family
    assert rows["fill_raw"].between(0.0, 1.0).all()
    plain = model.predict_family({key: value for key, value in family.items() if key != "fill_trees"}, rows.head(200)[table.columns], model.PRODUCTION)
    assert not np.allclose(plain["fill_raw"], rows["fill_raw"].head(200))
