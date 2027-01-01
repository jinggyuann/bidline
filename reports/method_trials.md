# Method trials, November 2026

Each method below comes from published statistics or forecasting research. Published results don't transfer automatically, so each one faced the same test on 2024-25 T1 to 2025-26 T2, predicted from earlier terms only. The sealed term played no part. Scripts are in `analysis/science/`.

**The rule, set before any result was seen.** A method stays only if it improves on at least 3 of the 4 terms and survives a Holm correction for testing many ideas (Holm 1979). Significance comes from a paired bootstrap that resamples whole courses, the block counterpart of a Diebold-Mariano test (1995).

**The score.** CRPS in e$ (Gneiting and Raftery 2007), which rewards ranges that are both accurate and narrow, so it can't be gamed by widening them. Interval scores (Winkler 1972) cross-check the 80% and 95% ranges. Gains are percentages of the current model's score, and higher is better.

## How much room there is

Twin sections share term, window, course and prof, so no model on this data can separate them. They differ from their group's middle by a typical e$3.44 for the min and e$3.34 for the median. The model's typical miss was e$5.70 and e$6.05 before these trials.

## Accuracy methods

| Method | Source | Min gain | Median gain | Terms better | Decision |
|---|---|---|---|---|---|
| Other-term and department history | Hierarchical forecasting | +0.21% | +0.90% | 3, 4 | Kept |
| Previous-window median | Time-series state | +0.24% | +0.63% | 3, 4 | Kept |
| Whole-course and twin results, previous window | Partial information | +0.36% | +0.75% | 3, 4 | Dropped: students can't enter them, and the section-only model is under 1% worse |
| 70% trees instead of 50% | Forecast combination (Bates and Granger 1969) | +0.03% | +0.46% | 1, 4 | Kept: passed once combined with the kept methods |
| Slower, deeper trees | Gradient boosting (Friedman 2001) | +0.29% | +0.17% | 4, 3 | Kept |
| Min at the middle of its error pattern | Point forecasts (Gneiting 2011) | +0.85% of absolute error | -0.05% | 3, 2 | Kept for the min only |
| Censored regression at e$10 | Tobit (1958), Buckley-James (1979) | +0.54% | +0.20% | 3, 4 | Dropped: failed when combined |
| Fitting the min directly | | +0.21% | no change | 4, 0 | Dropped: failed when combined |
| Supply shock against usual seats | Price theory | +0.08% | +0.38% | 4, 4 | Dropped: failed when combined |
| Prof history in Round 1 Window 1 | | +0.07% | +0.01% | 3, 3 | Dropped: too small |
| Market mood from the last same term | | +0.04% | +0.09% | 2, 2 | Dropped |
| Bagging 5 tree models | Breiman 1996 | +0.01% | +0.01% | 3, 2 | Dropped: no gain |
| Partial pooling of history | Efron and Morris 1977 | -0.12% | -0.02% | 0, 2 | Dropped |
| Recent trend in history | Exponential smoothing | -0.08% | -0.11% | 2, 0 | Dropped |
| Term state so far | Kalman-style running level | -0.07% | -0.27% | 2, 2 | Dropped |
| Monotone constraints | Shape restrictions | -0.10% | -0.12% | 0, 0 | Dropped |
| Shallower trees | | -0.21% | -0.37% | 0, 0 | Dropped |
| Robust L1 loss | Huber 1964 | -0.22% | -0.41% | 1, 0 | Dropped |

## Range methods

| Method | Source | Min gain | Median gain | Terms better | Decision |
|---|---|---|---|---|---|
| Widths from quantile models | Koenker and Bassett 1978 | +0.82% | +1.13% | 4, 4 | Kept, using the average of two bands |
| Spread from boosted trees | | +1.05% | +0.63% | 4, 4 | Passed, replaced by quantile widths |
| Conformalised quantile regression | Romano, Patterson and Candès 2019 | Interval score 7–12% better | Interval score 7–12% better | 4, 4 | Dropped: 80% ranges held 82–88%, wider than needed |
| Spread learned from unseen errors | | -0.89% | -0.12% | 0, 2 | Dropped |
| Past volatility in the spread | ARCH (Engle 1982) | -1.12% | -2.35% | 1, 2 | Dropped: some ranges exploded |
| Log volatility, limited | ARCH | -0.21% | -0.23% | 2, 3 | Dropped |
| Calibrate on the last term only | Weighted conformal (Barber et al. 2023) | -1.34% | -0.77% | 0, 1 | Dropped |
| Calibrate on the last 2 terms | Weighted conformal | 0.00% | +0.16% | 2, 2 | Dropped |
| Calibrate on the last 3 terms | Weighted conformal | -0.05% | -0.02% | 1, 1 | Dropped |

Quantile models with 120 small trees lost at most 0.21% against the larger ones, so the app uses the small ones.

## Combined, on development terms

| Measure | Before | Accuracy and range methods |
|---|---|---|
| CRPS, min | e$7.41 | e$7.28 |
| CRPS, median | e$7.81 | e$7.56 |
| Typical miss, min | e$5.70 | e$5.28 |
| Typical miss, median | e$6.05 | e$5.83 |
| 80% range held, min | 78.0% | 80.3% |
| 80% range held, median | 77.7% | 78.9% |

This combination includes the whole-course inputs that were later dropped. The tables at the top of this report show the shipped model.

## This term's results matter most

These compare windows after Round 1 Window 1.

| Inputs | Typical miss, min | Typical miss, median | 80% range held, min | 80% range held, median |
|---|---|---|---|---|
| Everything real | e$5.92 | e$6.65 | 79.7% | 79.2% |
| Own section real, separate model | e$5.97 | e$6.71 | 79.4% | 78.9% |
| Own section real, course-wide figures last year's | e$6.23 | e$7.03 | 75.2% | 72.0% |
| Nothing entered, separate model | e$6.55 | e$7.51 | 79.9% | 79.1% |
| Nothing entered, last year's numbers treated as real | e$6.54 | e$7.56 | 71.6% | 69.1% |

Last year's numbers treated as real was how the app worked. It stated 80% ranges that held about 70%, and about 56% in sections likely to fill up. Its 95% ranges held 75–80% in those sections. The separate model scored 8–9% better, in all 4 terms, and holds what it states, though its ranges are wider.

## Leftover seats at sections that usually sell out

**The problem.** A user reported FNCE101 section G1 with Chiraphol in Round 1A Window 1 with 16 seats: the app said about e$38 and e$46, and BOSS published e$50.99 and about e$63. The model that runs without this term's results gave every prof the same discount for extra seats and knew nothing about the section's earlier demand. Across all courses, sections with 4+ seats in Round 1A whose prof last had a Round 1 median of e$60 or more got a typical median of e$60.66 against a forecast of e$28.53.

**The rule** was the same as above, tested on the same four terms, with the two model families judged separately. The script is `analysis/science/t13_leftover.py`, and the Holm correction covers its 12 tests.

| Method | Model | Min gain | Median gain | Terms better | Decision |
|---|---|---|---|---|---|
| Prof's Round 1A record with 2+ seats, pulled towards the course | Results not entered | +1.33% | +1.59% | 4, 4 | Kept |
| Prof's last Round 1 price, with a seats interaction | Results not entered | +1.19% | +1.66% | 4, 4 | Kept |
| Both together | Results not entered | +1.62% | +2.08% | 4, 4 | Kept |
| Prof's Round 1A record | Results entered | +0.11% | +0.15% | 2, 3 | Dropped: failed the correction |
| Prof's last Round 1 price | Results entered | +0.07% | +0.16% | 2, 2 | Dropped: failed the correction |
| Both together | Results entered | +0.14% | +0.26% | 2, 3 | Dropped: failed the correction |

Quicker checks that didn't reach the formal test, on the results-not-entered model. Their ranges used the older spread method, which doesn't move these absolute errors much:

| Idea | Average min error | Average median error | Decision |
|---|---|---|---|
| Chosen inputs, for comparison | e$10.95 | e$11.63 | Kept |
| Without them | e$11.12 | e$11.92 | The previous model |
| Record built from 4+ seat windows instead of 2+ | e$11.02 | e$11.70 | Dropped |
| Pull the Round 1A median 25% towards the last Round 1 median | e$11.06 | e$11.77 | Dropped: fixes the dearest sections and hurts the rest |
| The same pull at 50% | e$11.29 | e$12.10 | Dropped |
| The same pull at 75% | e$11.61 | e$12.59 | Dropped |

Multiplying the leftover record by seats changed average error by under e$0.01 and was dropped.

**What it fixed and what it didn't.** On those dear sections the typical forecast median rose from e$28.53 to e$37.72, still well short of e$60.66. The chance a section fills barely moved for FNCE101: with 4+ seats in Round 1A it says about 24% against 45% in reality. So the Result page now also shows the prof's own Round 1A record once there are at least 5 such sections, which is the brief's third idea. It is a plain count, so it needs no accuracy test and doesn't feed the numbers.

