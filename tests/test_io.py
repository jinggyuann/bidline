"""Tests for loading, cleaning and validating the BOSS exports."""

import pandas as pd
import pytest

from bossbid import io


def make_row(**overrides):
    row = {
        "Term": "2024-25 Term 1",
        "Session": "Regular Academic Session",
        "Bidding Window": "Round 1 Window 1",
        "Course Code": "FNCE101",
        "Description": "Finance",
        "Section": "G1",
        "Vacancy": 45,
        "Opening Vacancy": 45,
        "Before Process Vacancy": 40,
        "D.I.C.E": 0,
        "After Process Vacancy": 0,
        "Enrolled Students": 45,
        "Median Bid": 30.0,
        "Min Bid": 20.0,
        "Instructor": " TAN WEI",
        "School/Department": "LKCSOB",
        "source_file": "2024-25_T1.xlsx",
    }
    row.update(overrides)
    return row


def make_frame(*rows):
    return io.clean(pd.DataFrame(list(rows)))


def write_export(path, title_rows):
    rows = [["Download BOSS Overall Results"] + [None] * 15] * title_rows
    rows = rows + [io.REQUIRED_COLUMNS]
    data = make_row()
    rows = rows + [[data[column] for column in io.REQUIRED_COLUMNS]]
    pd.DataFrame(rows).to_excel(path, header=False, index=False)


@pytest.mark.parametrize("title_rows", [0, 1])
def test_header_is_found_on_any_row(tmp_path, title_rows):
    path = tmp_path / "2024-25_T1.xlsx"
    write_export(path, title_rows)
    frame = io.read_export(path)
    assert len(frame) == 1
    assert frame["Course Code"].iloc[0] == "FNCE101"
    assert frame.attrs["header_row"] == title_rows


def test_missing_column_is_rejected(tmp_path):
    path = tmp_path / "bad.xlsx"
    pd.DataFrame([["Course Code", "Bidding Window", "Min Bid"], ["A", "B", 1]]).to_excel(
        path, header=False, index=False
    )
    with pytest.raises(io.DataValidationError, match="missing columns"):
        io.read_export(path)


def test_mac_metadata_files_are_ignored(tmp_path):
    (tmp_path / "2024-25_T1.xlsx").touch()
    (tmp_path / "._2024-25_T1.xlsx").touch()
    assert [path.name for path in io.list_exports(tmp_path)] == ["2024-25_T1.xlsx"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("SUN JIAN, YU SHIHAO", ["SUN JIAN", "YU SHIHAO"]),
        ("YU, SHIHAO, SUN JIAN", ["YU SHIHAO", "SUN JIAN"]),
        ("SUN JIAN, YU, SHIHAO", ["SUN JIAN", "YU SHIHAO"]),
        ("PAN SHAN CHI, GARY, BENJAMIN LEE", ["PAN SHAN CHI GARY", "BENJAMIN LEE"]),
        ("BENJAMIN LEE, PAN SHAN CHI, GARY", ["BENJAMIN LEE", "PAN SHAN CHI GARY"]),
        ("CALLAHAN, WILLIAM A.", ["CALLAHAN WILLIAM A."]),
        ("TAMAS MAKANY", ["TAMAS MAKANY"]),
        (None, []),
    ],
)
def test_split_people(raw, expected):
    assert io.split_people(raw) == expected


def test_same_team_merges_across_spellings():
    mapping = io.build_instructor_map(
        pd.Series(["SUN JIAN, YU SHIHAO", "YU SHIHAO, SUN JIAN", "YU, SHIHAO, SUN JIAN", "SUN JIAN, YU, SHIHAO"])
    )
    assert {team for team, _ in mapping.values()} == {"SUN JIAN, YU SHIHAO"}
    assert {count for _, count in mapping.values()} == {2}


def test_repeated_instructor_is_one_person():
    mapping = io.build_instructor_map(pd.Series(["TAMAS MAKANY, TAMAS MAKANY, TAMAS MAKANY"]))
    assert mapping["TAMAS MAKANY, TAMAS MAKANY, TAMAS MAKANY"] == ("TAMAS MAKANY", 1)


def test_hyphenated_spelling_is_the_same_person():
    mapping = io.build_instructor_map(pd.Series(["ALVIN SEE WEI-LIANG", "ALVIN SEE WEI LIANG"]))
    assert mapping["ALVIN SEE WEI-LIANG"][0] == mapping["ALVIN SEE WEI LIANG"][0]


def test_people_with_different_names_stay_separate():
    mapping = io.build_instructor_map(pd.Series(["KENNY CHNG", "CHNG WEI YAO, KENNY"]))
    assert mapping["KENNY CHNG"][0] != mapping["CHNG WEI YAO, KENNY"][0]


def test_window_order_matches_the_real_calendar():
    names = [
        "Round 1 Window 1",
        "Round 1 Window 2",
        "Round 1A Window 1",
        "Round 1A Window 3",
        "Round 1B Window 2",
        "Incoming Exchange Rnd 1C Win 1",
        "Incoming Exchange Rnd 1C Win 3",
        "Incoming Freshmen Rnd 1 Win 1",
        "Incoming Freshmen Rnd 1 Win 4",
        "Round 2 Window 1",
        "Round 2A Window 3",
    ]
    ranks = [io.parse_window(name)["window_rank"] for name in names]
    assert ranks == sorted(ranks)
    assert len(set(ranks)) == len(ranks)


def test_unknown_window_is_rejected():
    with pytest.raises(io.DataValidationError, match="unknown bidding window"):
        io.parse_window("Round 9 Window 1")


@pytest.mark.parametrize(
    ("window", "group"),
    [
        ("Round 1 Window 1", "R1 W1"),
        ("Round 1 Window 2", "R1 W2+"),
        ("Round 1A Window 3", "R1A W3"),
        ("Round 2 Window 3", "R2 W2+"),
        ("Round 2A Window 2", "R2A"),
    ],
)
def test_window_groups(window, group):
    assert io.parse_window(window)["window_group"] == group


def test_term_index_follows_the_brief():
    frame = make_frame(
        make_row(),
        make_row(**{"Term": "2022-23 Term 2", "source_file": "2022-23_T2.xls"}),
        make_row(**{"Term": "2026-27 Term 1", "source_file": "2026-27_T1.xlsx"}),
        make_row(**{"Term": "2024-25 Term 3A", "source_file": "2024-25_T3A.xlsx"}),
    )
    assert frame["tidx"].iloc[0] == 4
    assert frame["tidx"].iloc[1] == 1
    assert frame["tidx"].iloc[2] == 8
    assert pd.isna(frame["tidx"].iloc[3])


def test_no_bids_means_missing_price_not_zero():
    frame = make_frame(
        make_row(**{"Min Bid": 0.0, "Median Bid": 0.0, "After Process Vacancy": 40, "Enrolled Students": 5})
    )
    assert pd.isna(frame["min_bid"].iloc[0])
    assert pd.isna(frame["median_bid"].iloc[0])
    assert not frame["had_bids"].iloc[0]
    assert frame["price_needed"].iloc[0] == 10.0


def test_filled_section_needs_a_cent_above_min():
    frame = make_frame(make_row())
    assert frame["min_bid"].iloc[0] == 20.0
    assert frame["price_needed"].iloc[0] == 20.01
    assert not frame["undersubscribed"].iloc[0]


def test_section_with_seats_left_keeps_its_published_min():
    frame = make_frame(make_row(**{"After Process Vacancy": 3, "Enrolled Students": 42}))
    assert frame["min_bid"].iloc[0] == 20.0
    assert frame["undersubscribed"].iloc[0]


def test_negative_seats_are_not_modelled():
    frame = make_frame(make_row(**{"Before Process Vacancy": -1, "After Process Vacancy": -1}))
    assert frame["flag_overenrolled"].iloc[0]
    assert not frame["in_model"].iloc[0]


def test_zero_seats_are_not_modelled():
    frame = make_frame(make_row(**{"Before Process Vacancy": 0, "Min Bid": 0.0, "Median Bid": 0.0}))
    assert not frame["in_model"].iloc[0]


def test_capacity_placeholder_is_not_modelled():
    frame = make_frame(make_row(**{"Vacancy": 9999}))
    assert frame["flag_capacity_outlier"].iloc[0]
    assert not frame["in_model"].iloc[0]


@pytest.mark.parametrize(
    "overrides",
    [
        {"Term": "2024-25 Term 3A", "source_file": "2024-25_T3A.xlsx"},
        {"Bidding Window": "Incoming Freshmen Rnd 1 Win 1"},
        {"Bidding Window": "Incoming Exchange Rnd 1C Win 1"},
    ],
)
def test_other_terms_and_windows_are_not_modelled(overrides):
    assert not make_frame(make_row(**overrides))["in_model"].iloc[0]


def test_dice_return_is_explained_not_an_error():
    frame = make_frame(make_row(**{"Before Process Vacancy": 1, "D.I.C.E": 1, "After Process Vacancy": 2}))
    assert frame["flag_dice_returned_seat"].iloc[0]
    io.validate(frame)


@pytest.mark.parametrize(("raw", "expected"), [("SIS", "SCIS"), ("LKCSOB", "LKCSB"), ("SOA", "SOA")])
def test_schools_use_the_names_students_know(raw, expected):
    frame = make_frame(make_row(**{"School/Department": raw}))
    assert frame["school"].iloc[0] == expected
    assert frame["course_school"].iloc[0] == expected


def test_blank_instructor_is_kept():
    frame = make_frame(make_row(**{"Instructor": None}))
    assert frame["flag_blank_instructor"].iloc[0]
    assert frame["in_model"].iloc[0]


def test_title_uses_most_recent_term():
    frame = make_frame(
        make_row(**{"Term": "2022-23 Term 1", "source_file": "2022-23_T1.xls", "Description": "Old name"}),
        make_row(**{"Description": "New name", "Section": "G2"}),
    )
    assert set(frame["title"]) == {"New name"}
    assert set(frame["title_raw"]) == {"Old name", "New name"}


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"Min Bid": 5.0, "Median Bid": 5.0}, "below the e\\$10"),
        ({"Min Bid": 40.0, "Median Bid": 30.0}, "above Median Bid"),
        ({"source_file": "2023-24_T1.xls"}, "disagrees with file name"),
    ],
)
def test_validation_rejects_broken_rows(overrides, message):
    with pytest.raises(io.DataValidationError, match=message):
        io.validate(make_frame(make_row(**overrides)))


def test_validation_rejects_duplicate_keys():
    with pytest.raises(io.DataValidationError, match="duplicate"):
        io.validate(make_frame(make_row(), make_row()))


def test_sealed_term_needs_explicit_confirmation():
    with pytest.raises(PermissionError):
        io.load_sealed()


def test_loading_everything_needs_the_sealed_score(tmp_path):
    with pytest.raises(PermissionError):
        io.load_all(tmp_path)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    if not io.RAW_DIR.exists() or not list(io.RAW_DIR.glob("*.xls*")):
        pytest.skip("raw exports not available")
    base = tmp_path_factory.mktemp("build")
    frame = io.build(clean_dir=base / "clean", report_dir=base / "reports")
    return frame, base


def test_every_raw_row_is_kept(built):
    frame, _ = built
    assert len(frame) == 173092


def test_all_exports_are_present(built):
    frame, _ = built
    assert frame["source_file"].nunique() == 15
    assert frame["term"].nunique() == 15


def test_title_row_files_keep_their_data(built):
    frame, _ = built
    for term in ("2024-25 Term 3A", "2024-25 Term 3B"):
        assert (frame["term"] == term).sum() > 0


def test_instructors_have_no_stray_spaces(built):
    frame, _ = built
    names = frame["instructor"].dropna()
    assert (names == names.str.strip()).all()


def test_blank_instructors_survive(built):
    frame, _ = built
    assert frame["instructor"].isna().sum() == 2043


def test_only_placeholders_are_excluded_as_capacity(built):
    frame, _ = built
    assert set(frame.loc[frame["flag_capacity_outlier"], "course"]) == {
        "COR1001",
        "COR2001",
        "IS458",
        "IS462",
    }


def test_files_split_sealed_from_development(built):
    _, base = built
    dev = pd.read_csv(base / "clean" / io.DEV_PATH.name, usecols=["term", "sealed"])
    sealed = pd.read_csv(base / "clean" / io.SEALED_PATH.name, usecols=["term", "sealed"])
    assert io.SEALED_TERM not in set(dev["term"])
    assert set(sealed["term"]) == {io.SEALED_TERM}


def test_clean_file_round_trips(built):
    _, base = built
    dev = io.load_dev(base / "clean" / io.DEV_PATH.name)
    assert dev["section"].str.startswith("G").mean() > 0.9
    assert dev["in_model"].dtype == bool
    assert dev["min_bid"].isna().any()


def test_report_is_written_without_sealed_outcomes(built):
    _, base = built
    report = (base / "reports" / "data_quality.md").read_text()
    assert "no rows were lost" in report
    assert "2026-27 Term 1" in report
    assert (base / "reports" / "instructor_merges.csv").exists()
