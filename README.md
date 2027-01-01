<h1 align="center">Bidline</h1>

<p align="center">
  A bid-range model for BOSS, the course bidding system at Singapore Management University.<br>
  It predicts the minimum and median winning bid for a section, suggests a bid, and shows how often it has been right.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776ab" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/LightGBM-quantile%20models-2f9c6a" alt="LightGBM quantile models">
  <img src="https://img.shields.io/badge/Web-no%20framework%2C%20no%20server-f0b04a" alt="Web app with no framework and no server">
</p>

<p align="center">
  <img src="docs/screenshots/result.png" width="760" alt="The result screen: a possible min bid of about e$49, a possible median of about e$67, a suggested bid of e$58.17 and a 58% chance of getting in">
</p>

## The problem

BOSS is a pay-as-bid auction. You pay what you bid, so every e$ above what was needed is wasted, and every e$ too few loses the seat. Students bid against four years of published results and a lot of guesswork.

Bidline turns those past results into three answers for any section and bidding window: the likely minimum bid, the likely median bid, and the chance of getting in at a given bid.

## How well it works

The last term in the data, 2026-27 Term 1, was sealed. It was held out of all development and scored only at the end. On its 8,007 section-windows:

| | Min bid | Median bid |
|---|---|---|
| Typical miss | e$5.36 | e$5.70 |
| Within e$10 of the real price | 69% | 70% |
| Real price inside the 95% range | 95.8% | 95.7% |

Bids the model rated as a 90% chance won 93% of the time, and bids rated 95% won 96%.

The model does not claim to know the exact price. Sections of the same course, with the same professor in the same window, still end about e$3.40 away from their shared middle, so no model on this data can do better than that. What it does promise is that its ranges are honest: a stated 95% holds about 95% of the time. The full tables are in [`reports/sealed_result.md`](reports/sealed_result.md).

<p align="center">
  <img src="docs/screenshots/replay.png" width="760" alt="The replay screen: the model's answer for a past term using only earlier terms, compared with what really happened, including a case where the model missed">
</p>

The app can replay any past term: it shows what the model would have said using only the terms before it, then what really happened, including the misses.

## How it was tested

- **Past predicts future, never the reverse.** Every term is predicted from earlier terms only. There are no random splits, because a random split lets the model see the future.
- **A sealed final test.** One term was kept out of every modelling decision and scored once.
- **Rules set before results.** A new method was kept only if it improved at least 3 of 4 test terms and survived a Holm correction for testing many ideas at once. Significance comes from a paired bootstrap that resamples whole courses.
- **A score that cannot be gamed.** Ranges are scored with CRPS, which rewards being both accurate and narrow, so widening a range does not help.
- **Failures are recorded.** 27 algorithms were tried on the price, 26 ways of predicting the range and 18 bid set-ups. Two changes passed. The rest are written up in [`reports/ml_trials.md`](reports/ml_trials.md) and [`reports/method_trials.md`](reports/method_trials.md).

The model also keeps learning. Each new term is added with one command, and a version that keeps learning stays calibrated to within 0.5 points, against 5.7 points for one that stopped learning after 2023-24 ([`reports/walk_forward.md`](reports/walk_forward.md)).

## How it works

```
data/raw/ exports
    -> io.py          load, detect headers, clean, validate, flag
    -> features.py    section-window features, history, live signals
    -> model.py       fill chance, clearing price, min, median, calibration
    -> bench.py       rolling back-tests, walk-forward log -> reports/
    -> export.py      JSON -> web/public/data/
    -> web/           static app; computes everything in the browser
```

- **Will the section fill?** A logistic regression and boosted trees, averaged.
- **What price clears it?** Ridge regression and boosted trees, half each, with each professor's history as a signal.
- **Min and median bids.** LightGBM quantile models at 7 levels of each price's distribution, so every section gets its own range shape. Earlier terms then correct the levels per window, so a stated 80% holds 80% of the time.
- **Three model families.** The first window of a term has nothing earlier to learn from, and later windows differ depending on whether the student has entered this term's results so far.
- **The model runs in the browser.** The fitted models are exported as JSON and evaluated by `web/src/model.js`, so the app needs no server. A parity test keeps the browser's answers within 0.5 percentage points of the Python model.

Most of the work is in the data rules, not the models: window order that is not file order, prices that are blank rather than zero when nobody bid, columns that would leak a window's result into its own prediction. [`docs/boss-mechanics.md`](docs/boss-mechanics.md) and [`reports/data_quality.md`](reports/data_quality.md) cover these.

## Layout

```
src/bossbid/     The pipeline: io, features, model, bench, export
tests/           Data, feature and model tests, plus the Python to browser parity test
web/             The static app: plain JavaScript modules, no framework
analysis/        The method and machine-learning trials behind the reports
reports/         Generated results: sealed test, walk-forward log, benchmarks, trials
docs/            BOSS bidding rules and the app's data format
```

## Run it

BOSS results are SMU's data and are not included here. With your own Overall Results exports in `data/raw/`:

```bash
make setup     # create .venv and install
make data      # clean and validate the exports
make test      # run the tests
make bench     # replay past terms and write the reports
make export    # write the app's data
make serve     # open the app at http://127.0.0.1:8123
```

It needs Python 3.11 or later. LightGBM needs the OpenMP runtime on macOS (`brew install libomp`), and the parity test needs Node.
