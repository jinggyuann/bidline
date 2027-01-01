"""Load, clean and validate BOSS "Overall Results" exports.

Run `make data` to rebuild data/clean/ and reports/data_quality.md from data/raw/.

Rows are flagged rather than deleted, so every raw row can be accounted for.
The sealed term is written to its own file, and normal analysis should only
ever call `load_dev()`.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
REPORT_DIR = ROOT / "reports"
DEV_PATH = CLEAN_DIR / "sections_dev.csv.gz"
SEALED_PATH = CLEAN_DIR / "sections_sealed.csv.gz"

SEALED_TERM = "2026-27 Term 1"
MIN_LEGAL_BID = 10.0
BID_INCREMENT = 0.01
# BOSS exports use older labels. These are the names students actually use.
SCHOOL_NAMES = {"SIS": "SCIS", "LKCSOB": "LKCSB"}
# Every real class has fewer than 100 seats. Larger values are placeholders
# such as the 9999 listed for Internship and Community Service.
CAPACITY_OUTLIER = 100
HEADER_SCAN_ROWS = 10

REQUIRED_COLUMNS = [
    "Term",
    "Session",
    "Bidding Window",
    "Course Code",
    "Description",
    "Section",
    "Vacancy",
    "Opening Vacancy",
    "Before Process Vacancy",
    "D.I.C.E",
    "After Process Vacancy",
    "Enrolled Students",
    "Median Bid",
    "Min Bid",
    "Instructor",
    "School/Department",
]

# True chronological order, established from enrolment totals across windows
# and SMU's published dates. File order is NOT chronological: the Exchange and
# Freshmen windows are listed last but run between Round 1B and Round 2.
STAGE_ORDER = {"1": 1, "1A": 2, "1B": 3, "1C": 4, "F": 5, "2": 6, "2A": 7}

_REGULAR_WINDOW = re.compile(r"^Round (1A|1B|2A|1|2) Window (\d+)$")
_FRESHMEN_WINDOW = re.compile(r"^Incoming Freshmen Rnd 1 Win (\d+)$")
_EXCHANGE_WINDOW = re.compile(r"^Incoming Exchange Rnd 1C Win (\d+)$")
_TERM = re.compile(r"^(\d{4})-\d{2} Term (1|2|3A|3B)$")


class DataValidationError(ValueError):
    """Raised when an export breaks an assumption the model depends on."""


def find_header_row(raw: pd.DataFrame) -> int:
    """Return the index of the row holding the column names."""
    for index in range(min(HEADER_SCAN_ROWS, len(raw))):
        cells = {str(value).strip() for value in raw.iloc[index].tolist()}
        if {"Course Code", "Bidding Window", "Min Bid"} <= cells:
            return index
    raise DataValidationError("no header row found in the first rows of the sheet")


def read_export(path: Path) -> pd.DataFrame:
    """Read one export, whichever row its header is on."""
    raw = pd.read_excel(path, header=None, engine="calamine", dtype=object)
    header_row = find_header_row(raw)
    frame = raw.iloc[header_row + 1 :].copy()
    frame.columns = [str(value).strip() for value in raw.iloc[header_row].tolist()]
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise DataValidationError(f"{path.name}: missing columns {missing}")
    frame = frame.dropna(how="all")[REQUIRED_COLUMNS].reset_index(drop=True)
    frame["source_file"] = path.name
    frame.attrs["header_row"] = header_row
    return frame


def list_exports(raw_dir: Path = RAW_DIR) -> list[Path]:
    """List export files, ignoring macOS metadata."""
    paths = [
        path
        for path in sorted(raw_dir.glob("*.xls*"))
        if not path.name.startswith(("._", "~$")) and "__MACOSX" not in path.parts
    ]
    if not paths:
        raise DataValidationError(f"no exports found in {raw_dir}")
    return paths


def parse_window(name: str) -> dict:
    """Describe a bidding window, including its chronological rank."""
    match = _REGULAR_WINDOW.match(name)
    if match:
        stage, number, kind = match.group(1), int(match.group(2)), "regular"
    elif _FRESHMEN_WINDOW.match(name):
        stage, number, kind = "F", int(_FRESHMEN_WINDOW.match(name).group(1)), "freshmen"
    elif _EXCHANGE_WINDOW.match(name):
        stage, number, kind = "1C", int(_EXCHANGE_WINDOW.match(name).group(1)), "exchange"
    else:
        raise DataValidationError(f"unknown bidding window: {name!r}")
    return {
        "round": stage,
        "window_no": number,
        "window_kind": kind,
        "window_rank": STAGE_ORDER[stage] * 10 + number,
        "window_group": window_group(stage, number) if kind == "regular" else "",
    }


def window_group(stage: str, number: int) -> str:
    """Pool windows that share too little data to stand alone."""
    if stage == "1":
        return "R1 W1" if number == 1 else "R1 W2+"
    if stage == "2":
        return "R2 W1" if number == 1 else "R2 W2+"
    if stage == "2A":
        return "R2A"
    return f"R{stage} W{number}"


def split_people(raw: object) -> list[str]:
    """Split an Instructor cell into people.

    A comma separates people, but it also appears inside a name, either as
    `SURNAME, GIVEN` or as `FULL NAME, GIVEN`. So `SUN JIAN, YU, SHIHAO` is two
    people and `PAN SHAN CHI, GARY, BENJAMIN LEE` is also two people.
    """
    if raw is None or raw is pd.NA or (isinstance(raw, float) and np.isnan(raw)):
        return []
    tokens = [token.strip() for token in str(raw).split(",") if token.strip()]
    people = []
    index = 0
    while index < len(tokens):
        current = tokens[index]
        following = tokens[index + 1] if index + 1 < len(tokens) else None
        after = tokens[index + 2] if index + 2 < len(tokens) else None
        if following is None:
            people.append(current)
            index += 1
        elif " " not in current:
            people.append(f"{current} {following}")
            index += 2
        elif " " not in following and (after is None or " " in after):
            people.append(f"{current} {following}")
            index += 2
        else:
            people.append(current)
            index += 1
    return people


def person_key(name: str) -> tuple[str, ...]:
    """Identify a person regardless of word order or hyphenation."""
    return tuple(sorted(re.split(r"[\s-]+", name.strip())))


def build_instructor_map(raw_values: pd.Series) -> dict[str, tuple[str, int]]:
    """Map each raw Instructor string to a canonical team name and head count.

    A name is only merged with another that has exactly the same words, which
    keeps this conservative: `KENNY CHNG` stays separate from `CHNG WEI YAO KENNY`.
    """
    counts = raw_values.dropna().value_counts()
    display_votes: dict[tuple[str, ...], dict[str, int]] = {}
    people_by_raw = {}
    for raw, count in counts.items():
        people = split_people(raw)
        people_by_raw[raw] = people
        for person in people:
            votes = display_votes.setdefault(person_key(person), {})
            votes[person] = votes.get(person, 0) + int(count)
    display = {
        key: max(sorted(votes), key=lambda name: votes[name])
        for key, votes in display_votes.items()
    }
    mapping = {}
    for raw, people in people_by_raw.items():
        team = sorted({display[person_key(person)] for person in people})
        mapping[raw] = (", ".join(team), len(team))
    return mapping


def _latest_common(frame: pd.DataFrame, column: str) -> pd.Series:
    """For each course, the most common value in its most recent term."""
    latest = frame.groupby("course")["term_order"].transform("max")
    recent = frame[frame["term_order"] == latest]
    return recent.groupby("course")[column].agg(lambda values: values.value_counts().idxmax())


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn raw export rows into the typed, flagged section-window table."""
    frame = pd.DataFrame(index=raw.index)
    for target, source in {
        "term": "Term",
        "session": "Session",
        "window": "Bidding Window",
        "course": "Course Code",
        "title_raw": "Description",
        "section": "Section",
        "instructor_raw": "Instructor",
        "school": "School/Department",
    }.items():
        text = raw[source].astype("string").str.strip()
        frame[target] = text.mask(text == "")
    frame["school"] = frame["school"].replace(SCHOOL_NAMES)
    for target, source in {
        "capacity": "Vacancy",
        "opening_vacancy": "Opening Vacancy",
        "seats": "Before Process Vacancy",
        "dice": "D.I.C.E",
        "after_vacancy": "After Process Vacancy",
        "enrolled": "Enrolled Students",
    }.items():
        frame[target] = pd.to_numeric(raw[source], errors="raise").astype("int64")
    median_bid = pd.to_numeric(raw["Median Bid"], errors="raise").astype(float).round(2)
    min_bid = pd.to_numeric(raw["Min Bid"], errors="raise").astype(float).round(2)
    frame["source_file"] = raw["source_file"]

    terms = frame["term"].str.extract(_TERM)
    if terms.isna().any(axis=None):
        bad = frame.loc[terms[0].isna(), "term"].unique().tolist()
        raise DataValidationError(f"unparseable terms: {bad}")
    frame["start_year"] = terms[0].astype("int64")
    frame["term_code"] = terms[1].astype(str)
    frame["term_order"] = (frame["start_year"] - 2022) * 10 + frame["term_code"].map(
        {"1": 0, "2": 1, "3A": 2, "3B": 3}
    )
    regular_term = frame["term_code"].isin(["1", "2"])
    frame["regular_term"] = regular_term
    frame["tidx"] = ((frame["start_year"] - 2022) * 2 + (frame["term_code"] == "2").astype(int)).where(
        regular_term
    )
    frame["t2"] = (frame["term_code"] == "2").astype(int)

    windows = {name: parse_window(name) for name in frame["window"].dropna().unique()}
    for field in ("round", "window_no", "window_kind", "window_rank", "window_group"):
        frame[field] = frame["window"].map({name: info[field] for name, info in windows.items()})

    instructors = build_instructor_map(frame["instructor_raw"])
    frame["instructor"] = frame["instructor_raw"].map({raw_: pair[0] for raw_, pair in instructors.items()})
    frame["n_instructors"] = frame["instructor_raw"].map({raw_: pair[1] for raw_, pair in instructors.items()})
    frame["n_instructors"] = frame["n_instructors"].fillna(0).astype("int64")

    frame["title"] = frame["course"].map(_latest_common(frame, "title_raw"))
    frame["course_school"] = frame["course"].map(_latest_common(frame, "school"))

    frame["had_bids"] = min_bid > 0
    frame["min_bid"] = min_bid.where(frame["had_bids"])
    frame["median_bid"] = median_bid.where(frame["had_bids"])
    frame["seats_left"] = frame["after_vacancy"] > 0
    frame["undersubscribed"] = frame["seats_left"] | ~frame["had_bids"]
    frame["price_needed"] = np.where(
        frame["undersubscribed"], MIN_LEGAL_BID, min_bid + BID_INCREMENT
    ).round(2)

    frame["flag_capacity_outlier"] = frame["capacity"] >= CAPACITY_OUTLIER
    frame["flag_overenrolled"] = (frame["seats"] < 0) | (frame["enrolled"] > frame["capacity"])
    frame["flag_bids_without_seats"] = frame["had_bids"] & (frame["seats"] <= 0)
    frame["flag_dice_returned_seat"] = (frame["after_vacancy"] > frame["seats"]) & (frame["dice"] > 0)
    frame["flag_non_regular_session"] = frame["session"] != "Regular Academic Session"
    frame["flag_blank_instructor"] = frame["instructor"].isna()
    frame["in_model"] = (
        frame["regular_term"]
        & (frame["window_kind"] == "regular")
        & (frame["seats"] > 0)
        & ~frame["flag_capacity_outlier"]
    )
    frame["sealed"] = frame["term"] == SEALED_TERM
    return frame.drop(columns=["term_order"])


def validate(frame: pd.DataFrame) -> None:
    """Fail loudly if any assumption the model relies on stops being true."""
    problems = []
    for column in ("term", "session", "window", "course", "section"):
        if frame[column].isna().any():
            problems.append(f"{column} has blank values")
    keys = ["term", "window", "course", "section"]
    if frame.duplicated(keys).any():
        problems.append(f"{int(frame.duplicated(keys).sum())} duplicate section-window keys")
    bids = frame[frame["had_bids"]]
    if (bids["min_bid"] < MIN_LEGAL_BID).any():
        problems.append("Min Bid below the e$10 legal minimum")
    if (bids["min_bid"] > bids["median_bid"]).any():
        problems.append("Min Bid above Median Bid")
    if frame.loc[~frame["had_bids"], "median_bid"].notna().any():
        problems.append("Median Bid present on a row with no Min Bid")
    if (frame["capacity"] < 0).any():
        problems.append("negative capacity")
    unexplained = (frame["after_vacancy"] > frame["seats"]) & (frame["dice"] <= 0) & (frame["seats"] >= 0)
    if frame.loc[frame["in_model"], "after_vacancy"].lt(0).any():
        problems.append("negative After Process Vacancy on a modelled row")
    if unexplained[frame["in_model"]].any():
        problems.append("seats rose in a window with no DICE drop to explain it")
    named = frame["source_file"].str.extract(r"^(\d{4}-\d{2})_T(1|2|3A|3B)\.")
    term_from_name = named[0] + " Term " + named[1]
    disagrees = (term_from_name != frame["term"]).fillna(True)
    if disagrees.any():
        mismatched = frame.loc[disagrees, "source_file"].unique().tolist()
        problems.append(f"Term column disagrees with file name: {mismatched}")
    if problems:
        raise DataValidationError("; ".join(problems))


_TEXT_COLUMNS = {
    "round": "string",
    "term_code": "string",
    "section": "string",
    "window_group": "string",
}


def load_dev(path: Path = DEV_PATH) -> pd.DataFrame:
    """Load every term except the sealed one. Use this for all normal work."""
    return pd.read_csv(path, dtype=_TEXT_COLUMNS)


def load_sealed(*, confirm_final_score: bool = False, path: Path = SEALED_PATH) -> pd.DataFrame:
    """Load the sealed term. Only the one final scoring run may do this."""
    if not confirm_final_score:
        raise PermissionError("the sealed term is only for the final, one-time score")
    return pd.read_csv(path, dtype=_TEXT_COLUMNS)


def load_all(report_dir: Path = REPORT_DIR) -> pd.DataFrame:
    """Load every term. Only allowed once the sealed term has been scored."""
    if not (report_dir / "sealed_result.md").exists():
        raise PermissionError("run `make final` first: the sealed term hasn't been scored")
    return pd.concat([load_dev(), load_sealed(confirm_final_score=True)], ignore_index=True)


def _table(frame: pd.DataFrame) -> str:
    """Render a small table as Markdown."""
    columns = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def write_quality_report(frame: pd.DataFrame, accounting: pd.DataFrame, report_dir: Path = REPORT_DIR) -> None:
    """Write the data-quality report and the list of instructor merges.

    Anything built from bid outcomes uses development terms only, so the sealed
    term's results stay unseen.
    """
    report_dir.mkdir(parents=True, exist_ok=True)
    dev = frame[~frame["sealed"]]
    modelled = dev[dev["in_model"]]

    merges = (
        frame.dropna(subset=["instructor"])
        .groupby("instructor")["instructor_raw"]
        .agg(lambda values: sorted(set(values)))
        .reset_index()
    )
    merges = merges[merges["instructor_raw"].map(len) > 1]
    merges = merges.assign(
        n_variants=merges["instructor_raw"].map(len),
        variants=merges["instructor_raw"].map(" | ".join),
    )[["instructor", "n_variants", "variants"]]
    merges.to_csv(report_dir / "instructor_merges.csv", index=False)

    windows = (
        frame[frame["window_kind"] == "regular"]
        .pivot_table(index="window", columns="term", values="section", aggfunc="size", fill_value=0)
        .reset_index()
    )
    windows["rank"] = windows["window"].map(lambda name: parse_window(name)["window_rank"])
    windows = windows.sort_values("rank").drop(columns="rank")
    windows = windows[["window"] + [c for c in windows.columns if "Term 1" in c or "Term 2" in c]]

    profile = (
        modelled.groupby(["window_rank", "window"])
        .agg(
            rows=("section", "size"),
            got_bids=("had_bids", "mean"),
            min_above_10=("min_bid", lambda values: (values > MIN_LEGAL_BID).sum()),
            typical_min=("min_bid", "median"),
            typical_median=("median_bid", "median"),
            typical_seats=("seats", "median"),
            seats_left=("seats_left", "mean"),
        )
        .reset_index()
        .drop(columns="window_rank")
    )
    profile["min_above_10"] = (profile["min_above_10"] / profile["rows"]).map("{:.0%}".format)
    profile["got_bids"] = profile["got_bids"].map("{:.0%}".format)
    profile["seats_left"] = profile["seats_left"].map("{:.0%}".format)

    flags = pd.DataFrame(
        [
            (
                "Capacity placeholder (100+ seats)",
                int(dev["flag_capacity_outlier"].sum()),
                "excluded from the model",
                ", ".join(sorted(dev.loc[dev["flag_capacity_outlier"], "course"].unique())),
            ),
            (
                "Over-enrolled (negative seats or enrolled above capacity)",
                int(dev["flag_overenrolled"].sum()),
                "kept; negative-seat rows fall out because seats must be above 0",
                "",
            ),
            (
                "Bids recorded with no seats open",
                int(dev["flag_bids_without_seats"].sum()),
                "excluded from the model",
                "",
            ),
            (
                "After vacancy above before vacancy",
                int(dev["flag_dice_returned_seat"].sum()),
                "kept; a DICE drop returned a seat",
                "",
            ),
            ("Blank instructor", int(dev["flag_blank_instructor"].sum()), "kept; no prof history", ""),
            (
                "Non-regular session (1A, 1B, Modified, FT Workshop)",
                int(dev["flag_non_regular_session"].sum()),
                "kept and flagged",
                "",
            ),
        ],
        columns=["Issue", "Rows", "Handling", "Courses"],
    )

    titles = frame.groupby("course")["title_raw"].nunique()
    schools = frame.groupby("course")["school"].nunique()
    text = f"""# Data quality report

Generated by `make data`. Do not edit by hand.

## Summary

- {len(frame):,} rows were read from {len(accounting)} exports and {len(frame):,} were kept in the clean table, so no rows were lost.
- {int(frame["in_model"].sum()):,} rows are usable for modelling, of which {int(frame.loc[frame["sealed"], "in_model"].sum()):,} belong to the sealed term ({SEALED_TERM}).
- There are no duplicate section-window keys.
- Outcome figures below use development terms only. The sealed term's bids were not used.

## Row accounting

{_table(accounting)}

## Issues found

Counts cover development terms across all windows.

{_table(flags)}

## Names

- {frame["instructor_raw"].nunique():,} raw instructor strings became {frame["instructor"].nunique():,} instructors or teams. {len(merges):,} of those merged two or more spellings; see `reports/instructor_merges.csv`.
- {int((titles > 1).sum())} of {len(titles)} courses have more than one title, and {int((schools > 1).sum())} have more than one school. The clean table keeps each row's raw value and adds the most recent value as `title` and `course_school`.

## Windows by term

The window structure changed in 2024-25: Round 1 Window 2 stopped, and Round 1A Window 3 started.

{_table(windows)}

## What each window looks like (development terms, rows with seats)

`min_above_10` is the share of these rows whose published Min Bid is above e$10.

{_table(profile)}
"""
    (report_dir / "data_quality.md").write_text(text)


def build(raw_dir: Path = RAW_DIR, clean_dir: Path = CLEAN_DIR, report_dir: Path = REPORT_DIR) -> pd.DataFrame:
    """Rebuild the clean tables and the data-quality report."""
    exports = [read_export(path) for path in list_exports(raw_dir)]
    accounting = pd.DataFrame(
        {
            "file": [export["source_file"].iloc[0] for export in exports],
            "header_row": [export.attrs["header_row"] + 1 for export in exports],
            "rows_read": [len(export) for export in exports],
        }
    )
    raw = pd.concat(exports, ignore_index=True)
    frame = clean(raw)
    validate(frame)
    if len(frame) != int(accounting["rows_read"].sum()):
        raise DataValidationError("row count changed during cleaning")
    accounting["rows_kept"] = accounting["file"].map(frame["source_file"].value_counts())

    clean_dir.mkdir(parents=True, exist_ok=True)
    frame[~frame["sealed"]].to_csv(clean_dir / DEV_PATH.name, index=False)
    frame[frame["sealed"]].to_csv(clean_dir / SEALED_PATH.name, index=False)
    write_quality_report(frame, accounting, report_dir)
    return frame


if __name__ == "__main__":
    result = build()
    print(f"clean rows: {len(result):,}  modelled: {int(result['in_model'].sum()):,}")
    print(f"wrote {DEV_PATH}, {SEALED_PATH} and {REPORT_DIR / 'data_quality.md'}")
