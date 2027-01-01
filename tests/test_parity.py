"""The browser must give the same answers as Python."""

import json
import shutil
import subprocess

import pytest

from bossbid import export, io


@pytest.fixture(scope="module")
def pairs():
    if not export.PARITY_PATH.exists() or not (export.WEB_DATA / "bundle.json").exists():
        pytest.skip("run `make export` first")
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    output = subprocess.run([node, str(io.ROOT / "tests" / "parity.mjs")], capture_output=True, text=True, check=True)
    fixtures = json.loads(export.PARITY_PATH.read_text())
    return list(zip(fixtures, json.loads(output.stdout)))


def test_every_scenario_ran(pairs):
    assert len(pairs) >= 7


def test_brief_scenario_is_included(pairs):
    assert any(
        item["scenario"]["course"] == "FNCE101"
        and item["scenario"]["instructor"] == "CHIRAPHOL NEW CHIYACHANTANA"
        and item["scenario"]["rank"] == 21
        and item["scenario"]["seats"] == 16
        for item, _ in pairs
    )


def test_win_chance_matches_within_half_a_point(pairs):
    for fixture, answer in pairs:
        for bid, chance in fixture["expected"]["chance"].items():
            assert answer["chance"][bid] == pytest.approx(chance, abs=0.005)


def test_fill_chance_matches(pairs):
    for fixture, answer in pairs:
        assert answer["p_fill"] == pytest.approx(fixture["expected"]["p_fill"], abs=0.005)


def test_suggested_bids_match_to_a_few_cents(pairs):
    for fixture, answer in pairs:
        for target, bid in fixture["expected"]["bid"].items():
            assert answer["bid"][target] == pytest.approx(bid, abs=0.05)


def test_min_and_median_match(pairs):
    for fixture, answer in pairs:
        expected = fixture["expected"]
        assert answer["min"] == pytest.approx(expected["min"], abs=0.05)
        assert answer["median"] == pytest.approx(expected["median"], abs=0.05)
        assert answer["min_range"] == pytest.approx(expected["min_range"], abs=0.05)
        assert answer["median_range"] == pytest.approx(expected["median_range"], abs=0.05)
