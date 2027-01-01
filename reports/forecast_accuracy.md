# What 95% can honestly mean

From the statistician's review, scored on 2024-25 T1 to 2025-26 T2: 36,063 section-windows, trained on earlier terms only. The sealed term was not used. Scripts are in `analysis/forecast/`.

These figures used `Before Process Vacancy`, which includes seats dropped during a window. `reports/benchmarks.md` holds the re-measured results using seats visible at open.

**Bottom line:** 95% price accuracy is impossible. A 95% win chance is achievable, but only by bidding far above the median. Inside a min-to-median limit, contested sections win 65% of the time.

"Contested" means the model rated the section at least 50% likely to fill.

## Win rate and average bid

| Sections | Predicted min | Halfway | Predicted median | Rated 95% |
|---|---|---|---|---|
| All | 88% / e$20.0 | 90% / e$21.7 | 91% / e$23.4 | 97.1% / e$26.0 |
| Popular | 81% / e$28.6 | 83% / e$31.6 | 86% / e$34.6 | 96.7% / e$43.9 |
| Contested | 53% / e$35.3 | 58% / e$38.3 | 65% / e$41.4 | 94.9% / e$70.0 |
| Popular and contested | 51% / e$43.7 | 56% / e$48.2 | 63% / e$52.7 | 95.4% / e$89.5 |

Contested sections by window:

| Window | Predicted min | Predicted median | Rated 95% |
|---|---|---|---|
| R1W1 | 52% / e$28.3 | 81% / e$40.8 | 97.1% / e$51.5 |
| R1A W1 | 43% / e$36.1 | 62% / e$44.4 | 95.3% / e$70.7 |
| R1A W2 | 48% / e$39.3 | 56% / e$44.2 | 94.6% / e$76.4 |
| R1A W3 | 53% / e$39.4 | 59% / e$42.3 | 95.3% / e$79.1 |
| R1B | 56% / e$36.5 | 61% / e$40.0 | 94.2% / e$80.1 |
| R2 | 66% / e$33.7 | 72% / e$37.5 | 93.5% / e$64.8 |

Contested cost curve: 61% at e$39, 71% at e$45, 81% at e$51, 90% at e$60, 95% at e$70.

## The four meanings of 95%

| Meaning | Achieved | Cost | Verdict |
|---|---|---|---|
| A bid wins at least 95%, contested | 94.9% | e$70.0, about e$29 above predicted median | Achievable; conflicts with bidding near the min |
| A range holds the true min or median 95% of the time | 94.2% overall, 93.8% contested | Contested e$13–83 for min, e$17–90 for median | Nearly achieved; too wide to guide a bid |
| A price prediction lands within 5% of the actual, contested | 8.1% for min, 14.4% for median | 95% of predictions would need about ±135–161% | Not achievable |
| The stated chance matches reality within 5 points | Pooled gap under 1 point; each window within 4.1 | By window and term, 61% within 5 points and 89% within 10 | Achievable on average, not every term |

## Why price can't be predicted to 5%

Twin sections share the same term, window, course and instructor, so their disagreement is noise that no model on this data can remove. It accounts for 56–91% of squared error. Even a perfect model would land within 5% on about 25% of sections, and 40% at best. Better modelling could cut remaining error by about 5–11%, with the most room in R1W1.

## Recommended structure

- **Bid on `price_needed`, display published min and median.** 53% of published mins above e$10 came from sections with seats left, overstating the price by about e$11. Cost for 90% wins drops from e$22.55 to e$17.35.
- **Fill chance:** logistic, pooled by Round 1 stages and Round 2 stages.
- **Clearing price if it fills:** ridge with alpha 300, later windows pooled with window dummies, R1W1 separate.
- **Spread:** only seats, predicted level and popularity.
- **Quantiles:** from earlier terms only.
- **Min and median:** same ridge, with min derived from the median and gap so min can't exceed median.
- **R1W1 median:** average the prior-term anchor with the ridge. Within e$10 rises from 84% to 86%, and popular from 59% to 66%.
- **Skip:** per-window fits, course shrinkage and gradient boosting, none of which clearly helped.

## Stability

| Term | Win at rated 95%, contested | Promised against won (points) |
|---|---|---|
| 2024-25 T1 | 93.8% | -7.4 |
| 2024-25 T2 | 93.3% | +2.9 |
| 2025-26 T1 | 97.2% | +4.4 |
| 2025-26 T2 | 95.2% | +3.1 |

In 2024-25 T1, Round 1A Window 1 won 23–27 points below promise at the 50–70% settings. That was the first term after Round 1 Window 2 ended, which is the likely cause, though this is judgement. Warn after any change in window structure.

## What the data cannot answer

- Class timings, which may explain part of the noise.
- Individual bids and true bid distributions.
- Whether a student is eligible for a section's seats in a given window.
- How bidders react if many students use this tool.
- What losing a section costs a student.
- Stability beyond four scored terms, which the sealed term must confirm.
