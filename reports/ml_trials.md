# Machine-learning trials, December 2026

This was a search across machine learning for anything that beats the model, with the winners built in. 27 algorithms were tried on the price, 26 ways of predicting the whole range, and 18 set-ups for the bid. Two changes passed and now run in the app. Scripts are in `analysis/ml/`, and this report is written by `analysis/ml/b7_report.py`.

**The rule** was the one from November, set before any result was seen. Every method predicts 2024-25 T1 to 2025-26 T2 from earlier terms only. A method stays only if it improves on at least 3 of the 4 terms and survives a Holm correction (Holm 1979) across all 244 tests in this round. The kept methods are held to its strictest step: a p-value under 0.00020. Significance comes from a paired bootstrap that resamples whole courses. The sealed term played no part.

**The score** for the min and median is CRPS in e$ (Gneiting and Raftery 2007), which rewards ranges that are both accurate and narrow. Gains are percentages of the November model's score, and higher is better. The score for bids is the brief's: the average bid needed to really win 90% of the time.

## What changed

1. **The min and median now come from quantile models.** The November model predicted a centre and a width, then borrowed the shape of the range from all sections in the same window. The new one fits a separate LightGBM model for 7 levels of each price's distribution (2.5%, 10%, 30%, 50%, 70%, 90%, 97.5%), so each section gets its own shape. That matters most near the e$10 floor, where a fifth of published mins sit. Earlier terms then correct the levels, per window, so a stated 80% holds 80% of the time.
2. **The chance a section fills now averages two models:** the logistic regression from before and boosted trees, half each, as log-odds.

The clearing price that sets the bids is unchanged. Nothing tested improved it.

## What it bought, on development terms

With this term's results entered:

| Measure | November model | December model |
|---|---|---|
| CRPS, min | e$7.31 | e$7.19 |
| Typical miss, min | e$5.31 | e$5.23 |
| Average miss, min | e$9.62 | e$9.49 |
| Within e$10, min | 69.1% | 68.9% |
| 80% range held, min | 79.8% | 81.1% |
| 80% range width, min | e$23.81 | e$23.85 |
| 95% range held, min | 94.8% | 95.1% |
| 95% range width, min | e$43.69 | e$39.64 |
| CRPS, median | e$7.63 | e$7.49 |
| Typical miss, median | e$5.96 | e$5.79 |
| Average miss, median | e$9.95 | e$9.83 |
| Within e$10, median | 69.1% | 68.7% |
| 80% range held, median | 78.8% | 80.5% |
| 80% range width, median | e$26.43 | e$26.36 |
| 95% range held, median | 94.3% | 94.6% |
| 95% range width, median | e$46.16 | e$44.61 |
| Bid for 80% real wins, all sections | e$11.69 | e$11.67 |
| Bid for 90% real wins, all sections | e$18.02 | e$17.68 |
| Bid for 95% real wins, all sections | e$23.42 | e$23.06 |
| Bid for 80% real wins, contested | e$51.60 | e$52.04 |
| Bid for 90% real wins, contested | e$61.57 | e$62.66 |
| Bid for 95% real wins, contested | e$72.44 | e$71.99 |
| Bid for 80% real wins, popular, Round 1A Window 1 | e$51.18 | e$49.95 |
| Bid for 90% real wins, popular, Round 1A Window 1 | e$63.73 | e$59.57 |
| Bid for 95% real wins, popular, Round 1A Window 1 | e$82.35 | e$80.88 |
| Fill log-loss | 0.2870 | 0.2751 |
| Fill AUC | 0.911 | 0.919 |
| Promise gap, points | 1.25 | 0.52 |

Without them:

| Measure | November model | December model |
|---|---|---|
| CRPS, min | e$8.35 | e$8.17 |
| Typical miss, min | e$6.19 | e$6.18 |
| Average miss, min | e$10.97 | e$10.77 |
| Within e$10, min | 64.6% | 64.2% |
| 80% range held, min | 79.7% | 80.5% |
| 80% range width, min | e$26.83 | e$26.27 |
| 95% range held, min | 94.6% | 94.8% |
| 95% range width, min | e$50.21 | e$44.73 |
| CRPS, median | e$8.94 | e$8.74 |
| Typical miss, median | e$7.36 | e$7.24 |
| Average miss, median | e$11.63 | e$11.54 |
| Within e$10, median | 62.0% | 61.6% |
| 80% range held, median | 79.6% | 80.2% |
| 80% range width, median | e$31.46 | e$30.02 |
| 95% range held, median | 94.5% | 95.0% |
| 95% range width, median | e$54.48 | e$50.27 |
| Bid for 80% real wins, all sections | e$11.21 | e$11.22 |
| Bid for 90% real wins, all sections | e$17.46 | e$17.07 |
| Bid for 95% real wins, all sections | e$24.09 | e$23.58 |
| Bid for 80% real wins, contested | e$53.53 | e$53.52 |
| Bid for 90% real wins, contested | e$66.06 | e$67.72 |
| Bid for 95% real wins, contested | e$79.33 | e$79.11 |
| Bid for 80% real wins, popular, Round 1A Window 1 | e$48.57 | e$47.69 |
| Bid for 90% real wins, popular, Round 1A Window 1 | e$64.02 | e$63.57 |
| Bid for 95% real wins, popular, Round 1A Window 1 | e$75.72 | e$78.11 |
| Fill log-loss | 0.2804 | 0.2689 |
| Fill AUC | 0.907 | 0.915 |
| Promise gap, points | 2.10 | 1.48 |

"Contested" means a fill chance of 50% or more by each model's own reckoning, so the two columns cover slightly different sections on those rows.

The predicted min and median are still typically about e$5 to e$6 off. The gain is in the ranges: the 95% range is e$4.05 narrower for the min and e$1.55 narrower for the median, and holds as often.

## The formal test

| Test | Model | Gain | Terms better | p-value | Passes |
|---|---|---|---|---|---|
| Quantile models, min | This term's results entered | +1.65% | 4 of 4 | 0.000005 | Yes |
| Quantile models, median | This term's results entered | +1.81% | 4 of 4 | 0.000005 | Yes |
| Both changes, win-chance score | This term's results entered | +2.88% | 4 of 4 | 0.000005 | Yes |
| Quantile models, min | Not entered | +2.10% | 4 of 4 | 0.000005 | Yes |
| Quantile models, median | Not entered | +2.19% | 4 of 4 | 0.000005 | Yes |
| Both changes, win-chance score | Not entered | +2.80% | 4 of 4 | 0.000005 | Yes |

p-values come from 200,000 bootstrap draws. The smallest one this can show is 0.000005.

## The unseen term

2026-27 Term 1 played no part in any choice above. It was rescored once after the model was fixed. `reports/sealed_result.md` has the full tables.

| Sections | Measure | November model | December model |
|---|---|---|---|
| All sections | Typical miss, min | e$5.33 | e$5.36 |
| All sections | Typical miss, median | e$5.84 | e$5.70 |
| All sections | Within e$10, min | 69.3% | 69.1% |
| All sections | Within e$10, median | 70.6% | 70.2% |
| All sections | 95% range held, min | 95.0% | 95.8% |
| All sections | 95% range held, median | 95.8% | 95.7% |
| All sections | 80% range held, min | 80.3% | 80.9% |
| All sections | 80% range held, median | 80.8% | 81.4% |
| All sections | 80% range width, min | e$23.10 | e$23.28 |
| All sections | 95% range width, min | e$42.20 | e$39.41 |
| All sections | 80% range width, median | e$25.80 | e$26.00 |
| All sections | 95% range width, median | e$45.12 | e$43.21 |
| All sections | Bid for 80% real wins | e$13.50 | e$13.65 |
| All sections | Bid for 90% real wins | e$20.38 | e$20.30 |
| All sections | Bid for 95% real wins | e$27.32 | e$26.98 |
| All sections | Rated 90%: real wins and average bid | 93% / e$23.49 | 93% / e$23.32 |
| All sections | Rated 95%: real wins and average bid | 96% / e$28.79 | 96% / e$28.40 |
| Contested | Typical miss, min | e$10.77 | e$10.24 |
| Contested | Typical miss, median | e$8.54 | e$8.69 |
| Contested | Within e$10, min | 47.4% | 49.3% |
| Contested | Within e$10, median | 54.4% | 54.7% |
| Contested | 95% range held, min | 95.1% | 94.8% |
| Contested | 95% range held, median | 96.0% | 95.8% |
| Contested | 80% range held, min | 80.5% | 78.9% |
| Contested | 80% range held, median | 81.8% | 81.5% |
| Contested | 80% range width, min | e$42.53 | e$40.72 |
| Contested | 95% range width, min | e$65.23 | e$58.95 |
| Contested | 80% range width, median | e$41.45 | e$39.57 |
| Contested | 95% range width, median | e$67.83 | e$61.87 |
| Contested | Bid for 80% real wins | e$49.33 | e$49.40 |
| Contested | Bid for 90% real wins | e$58.90 | e$59.52 |
| Contested | Bid for 95% real wins | e$66.90 | e$65.83 |
| Contested | Rated 90%: real wins and average bid | 91% / e$58.90 | 90% / e$58.00 |
| Contested | Rated 95%: real wins and average bid | 97% / e$69.80 | 96% / e$68.70 |
| Popular | Typical miss, min | e$11.44 | e$10.82 |
| Popular | Typical miss, median | e$8.63 | e$9.08 |
| Popular | Within e$10, min | 44.9% | 47.4% |
| Popular | Within e$10, median | 55.1% | 52.4% |
| Popular | 95% range held, min | 94.1% | 93.0% |
| Popular | 95% range held, median | 95.0% | 93.7% |
| Popular | 80% range held, min | 78.5% | 78.8% |
| Popular | 80% range held, median | 79.4% | 79.0% |
| Popular | 80% range width, min | e$43.07 | e$42.15 |
| Popular | 95% range width, min | e$71.64 | e$62.81 |
| Popular | 80% range width, median | e$42.21 | e$41.12 |
| Popular | 95% range width, median | e$71.72 | e$66.15 |
| Popular | Bid for 80% real wins | e$28.99 | e$28.43 |
| Popular | Bid for 90% real wins | e$39.20 | e$38.38 |
| Popular | Bid for 95% real wins | e$52.36 | e$48.58 |
| Popular | Rated 90%: real wins and average bid | 92% / e$42.51 | 92% / e$41.64 |
| Popular | Rated 95%: real wins and average bid | 96% / e$52.36 | 96% / e$51.24 |

On the unseen term the predicted min and median came about as close as before. The 95% ranges are narrower and held as often across all sections. On popular sections they held 93.0% for the min and 93.7% for the median, against 94.1% and 95.0% before, so treat a popular section's 95% range as closer to 93%.

## Every algorithm tried on the price

Each algorithm predicted the median and the min-median gap, in three roles: alone, in place of the November model's boosted trees (30% ridge, 70% the algorithm), and added to the November model as an equal partner. The ranges kept the November widths, so these columns measure accuracy only.

| Algorithm | Family | Alone, min | Alone, median | Replacing the trees, min | Replacing the trees, median | Added as a partner, min | Added as a partner, median | Decision |
|---|---|---|---|---|---|---|---|---|
| LightGBM reading course and prof as categories | Boosted trees | -0.22% | +0.37% | +0.43% | +0.66% | +0.56% | +0.72% | Small gain; beaten by the quantile models below |
| XGBoost | Boosted trees | +0.03% | +0.54% | +0.38% | +0.50% | +0.31% | +0.37% | Small gain; beaten by the quantile models below |
| LightGBM | Boosted trees | +0.00% | +0.42% | +0.33% | +0.42% | +0.30% | +0.34% | Small gain; beaten by the quantile models below |
| CatBoost | Boosted trees | -0.13% | +0.39% | +0.25% | +0.36% | +0.33% | +0.38% | Small gain; beaten by the quantile models below |
| CatBoost reading course and prof as categories | Boosted trees | -0.22% | +0.26% | +0.26% | +0.32% | +0.44% | +0.49% | Small gain; beaten by the quantile models below |
| The same, each split sees 60% of inputs | Boosted trees | -0.00% | +0.28% | +0.15% | +0.17% | +0.12% | +0.13% | No real gain |
| LightGBM with a small regression in each leaf | Boosted trees | +0.32% | +0.51% | +0.27% | +0.15% | +0.25% | +0.21% | No real gain |
| The same, settings searched on the latest training term | Boosted trees | +0.05% | +0.20% | +0.19% | +0.14% | +0.21% | +0.19% | No real gain |
| Boosted trees, scikit-learn (the November model) | Boosted trees | -0.33% | -0.10% | -0.00% | +0.00% | -0.00% | +0.00% | Part of the November model |
| Random forest | Trees | -0.35% | -0.18% | -0.04% | -0.04% | +0.22% | +0.25% | No real gain |
| Extremely randomised trees | Trees | -0.49% | -0.47% | -0.05% | -0.18% | +0.31% | +0.30% | Small gain; beaten by the quantile models below |
| Additive model on splines (GAM) | Smooth | -0.69% | -1.28% | -0.86% | -1.61% | -0.06% | -0.37% | Dropped: worse |
| Trees fitted to the ridge's leftovers | Boosted trees | -0.98% | -1.64% | -0.87% | -1.71% | -0.19% | -0.52% | Dropped: worse |
| Neural network, PyTorch, 3 runs averaged | Neural network | -2.86% | -3.98% | -0.99% | -1.91% | +0.15% | -0.22% | No real gain |
| Neural network with a learned vector per course and prof | Neural network | -4.98% | -6.18% | -1.24% | -2.00% | +0.64% | +0.42% | Small gain; beaten by the quantile models below |
| Nearest neighbours | Neighbours | -3.94% | -3.73% | -2.14% | -2.10% | -0.31% | -0.21% | Dropped: worse |
| Kernel ridge, RBF kernel (Nyström) | Smooth | -2.76% | -3.41% | -1.62% | -2.38% | -0.20% | -0.56% | Dropped: worse |
| Elastic net | Linear | -1.43% | -2.25% | -1.49% | -2.47% | -0.30% | -0.67% | Dropped: worse |
| Lasso | Linear | -1.42% | -2.25% | -1.50% | -2.47% | -0.30% | -0.67% | Dropped: worse |
| Automatic relevance determination | Linear | -1.19% | -2.41% | -1.26% | -2.62% | -0.12% | -0.72% | Dropped: worse |
| Support vector machine, RBF kernel | Smooth | -4.94% | -6.16% | -2.23% | -3.27% | -0.23% | -0.64% | Dropped: worse |
| Ridge with an intercept per course and prof (mixed effects) | Linear | -1.82% | -3.27% | -1.85% | -3.32% | -0.48% | -1.07% | Dropped: worse |
| Ridge regression | Linear | -1.91% | -3.41% | -1.91% | -3.41% | -0.50% | -1.11% | Part of the November model |
| Bayesian ridge | Linear | -2.36% | -4.23% | -2.19% | -3.92% | -0.63% | -1.32% | Dropped: worse |
| Huber robust regression | Linear | -4.67% | -6.48% | -3.57% | -5.30% | -1.12% | -1.80% | Dropped: worse |
| Neural network, scikit-learn | Neural network | -8.71% | -12.20% | -4.13% | -6.27% | -0.51% | -1.01% | Dropped: worse |
| LightGBM with dropout (DART) | Boosted trees | broke | broke | broke | broke | broke | broke | Dropped: its predictions broke down, with errors several times larger |

Boosted trees are the right family for this data. Every linear, kernel, neighbour and neural method was worse alone, and none added enough as a partner to pass. The other boosting libraries beat scikit-learn's by under 0.7%, which is less than the quantile models gain.

## Predicting the whole range

These replace the centre-and-width design. Each was corrected on earlier terms the same way.

| Method | Min gain | Median gain | Terms better | Size of the models file | Decision |
|---|---|---|---|---|---|
| One LightGBM model per level, 19 levels, 300 trees of 24 leaves | +2.14% | +2.23% | 4, 4 | about 60 MB | Passed, but too large for the browser |
| The same, 11 levels | +2.04% | +2.26% | 4, 4 | about 35 MB | Passed, but too large for the browser |
| The same, 7 levels | +1.86% | +2.07% | 4, 4 | about 22 MB | Passed, but too large for the browser |
| The same, 5 levels | +1.59% | +2.03% | 4, 4 | about 16 MB | Passed, but too large for the browser |
| LightGBM, 7 levels, 400 trees of up to 32 leaves | +1.97% | +2.07% | 4, 4 | about 38 MB | Passed, but too large for the browser |
| LightGBM, 7 levels, 150 trees of 24 leaves | +1.79% | +1.94% | 4, 4 | about 11 MB | Passed, but too large for the browser |
| LightGBM, 7 levels, 200 trees of 16 leaves | +1.75% | +1.87% | 4, 4 | 4.9 MB with shared thresholds | Kept: the smallest that holds most of the gain |
| LightGBM, 11 levels, 200 trees of 16 leaves, no row or input sampling | +1.56% | +1.54% | 4, 4 | not measured | Passed, beaten by LightGBM |
| LightGBM, 11 levels, 120 trees of 8 leaves | +0.46% | +0.32% | 2, 2 | not measured | Dropped |
| scikit-learn boosting, 7 levels, 400 deep trees | +0.88% | +1.63% | 3, 4 | not measured | Passed, beaten by LightGBM |
| scikit-learn boosting, 7 levels, 300 trees with input sampling | +1.13% | +1.83% | 3, 4 | not measured | Passed, beaten by LightGBM |
| scikit-learn boosting, 11 levels, 200 trees | +0.82% | +1.07% | 3, 4 | not measured | Passed, beaten by LightGBM |
| scikit-learn boosting, 19 levels, 120 small trees | +0.07% | -0.11% | 2, 2 | not measured | Dropped |
| The same, 11 levels | -0.10% | -0.15% | 1, 2 | not measured | Dropped |
| The same, 7 levels | -0.36% | -0.24% | 1, 2 | not measured | Dropped |
| The same, 5 levels | -0.45% | -0.27% | 1, 2 | not measured | Dropped |
| CatBoost, one model for all 7 levels | +0.07% | +0.80% | 3, 3 | not measured | Dropped |
| XGBoost, one model for all 7 levels | +0.65% | +0.30% | 4, 2 | not measured | Dropped |
| Neural network with 7 outputs that can't cross | -2.68% | -4.48% | 1, 0 | not measured | Dropped |
| Small quantile models of the November model's unseen errors | +0.86% | -0.27% | 3, 1 | not measured | Dropped |
| The same with larger LightGBM models | +0.98% | -0.01% | 3, 1 | not measured | Dropped |
| Hurdle: a classifier for 'on the e$10 floor' plus a price model above it | -0.39% | +0.76% | 2, 3 | not measured | Dropped |
| Hurdle averaged with the November model | +0.86% | +1.28% | 4, 4 | not measured | Passed, beaten by LightGBM |
| Histogram: a classifier over 35 price bins | +1.31% | +0.92% | 4, 3 | not measured | Passed, beaten by LightGBM |
| Histogram averaged with the November model | +2.11% | +1.92% | 4, 4 | not measured | Passed, but needs both models in the browser |
| 19-level LightGBM averaged with the November model | +2.16% | +2.07% | 4, 4 | not measured | Passed, but needs both models in the browser |

Size decides this. The largest LightGBM models gain about 2.2%, and small ones gain nothing, because a small model can't learn a separate shape for each kind of section. The chosen set keeps most of the gain in a models file under 5 MB. scikit-learn's quantile trees were weaker on the min, because they don't reset each leaf to the exact quantile of its rows and so handle the e$10 floor badly.

## The bid: who fills, and what clears

Win-chance score is a Brier score of "would this bid have won", averaged over 12 bids from e$10 to e$150.

| Method | Cost of 90% real wins, all | Contested | Popular, Round 1A Window 1 | Fill log-loss | Promise gap | Win-chance score | Decision |
|---|---|---|---|---|---|---|---|
| November model (logistic regression) | e$18.02 | e$61.57 | e$63.73 | 0.2870 | 1.25 |  | Replaced |
| Fill chance: scikit-learn boosted trees | e$17.72 | e$61.50 | e$59.86 | 0.2759 | 0.16 | +2.97% | Passed; the average is steadier on contested sections |
| Fill chance: scikit-learn boosted trees, averaged with the logistic model | e$17.68 | e$61.26 | e$59.57 | 0.2751 | 0.52 | +2.88% | Kept |
| Fill chance: LightGBM | e$17.70 | e$61.28 | e$60.69 | 0.2747 | 0.24 | +3.41% | Passed; not needed |
| Fill chance: LightGBM, averaged with the logistic model | e$17.67 | e$62.68 | e$61.80 | 0.2737 | 0.63 | +3.30% | Passed; not needed |
| Fill chance: XGBoost | e$17.75 | e$61.55 | e$60.39 | 0.2748 | 0.14 | +3.32% | Passed; not needed |
| Fill chance: XGBoost, averaged with the logistic model | e$17.69 | e$61.31 | e$61.72 | 0.2745 | 0.62 | +3.05% | Passed; not needed |
| Fill chance: CatBoost | e$17.68 | e$62.89 | e$60.82 | 0.2756 | 0.59 | +3.11% | Passed; not needed |
| Fill chance: CatBoost, averaged with the logistic model | e$17.66 | e$61.16 | e$61.72 | 0.2742 | 0.54 | +3.24% | Passed; not needed |
| Fill chance: LightGBM with categories | e$17.55 | e$62.56 | e$60.54 | 0.2776 | 0.21 | +3.20% | Passed; not needed |
| Fill chance: LightGBM with categories, averaged with the logistic model | e$17.75 | e$61.19 | e$61.36 | 0.2720 | 0.62 | +3.97% | Passed; not needed |
| Fill chance: Random forest | e$17.76 | e$61.42 | e$61.46 | 0.2802 | 0.26 | +2.56% | Passed; not needed |
| Fill chance: Random forest, averaged with the logistic model | e$17.71 | e$61.32 | e$62.96 | 0.2764 | 0.78 | +2.61% | Passed; not needed |
| Clearing price: LightGBM quantile models (200 trees) | e$18.12 | e$63.82 | e$70.34 | 0.2870 | 1.31 | +1.00% | Dropped: the bid for 90% real wins costs more on contested sections |
| Clearing price: LightGBM quantile models (200 trees), with the new fill chance | e$17.98 | e$63.39 | e$67.65 | 0.2737 | 0.56 | +4.14% | Dropped: the bid for 90% real wins costs more on contested sections |
| Clearing price: LightGBM quantile models (200 trees), averaged with the November model | e$18.04 | e$61.80 | e$64.37 | 0.2870 | 1.20 | +0.70% | Dropped: the bid for 90% real wins costs more on contested sections |
| Clearing price: LightGBM quantile models (300 trees) | e$18.11 | e$64.03 | e$71.49 | 0.2870 | 1.33 | +1.01% | Dropped: the bid for 90% real wins costs more on contested sections |
| Clearing price: LightGBM quantile models (300 trees), with the new fill chance | e$17.97 | e$63.63 | e$69.02 | 0.2737 | 0.57 | +4.13% | Dropped: the bid for 90% real wins costs more on contested sections |
| Clearing price: LightGBM quantile models (300 trees), averaged with the November model | e$18.04 | e$61.93 | e$65.81 | 0.2870 | 1.26 | +0.72% | Dropped: the bid for 90% real wins costs more on contested sections |

Every tree classifier beat the logistic model on the fill chance, and the stated chances moved much closer to real wins. Quantile models for the clearing price scored better on average but asked for higher bids on contested sections, which is the case that matters, so the clearing price stays as it was.

## Not tested, and why

- **Tabular foundation models (TabPFN and similar) and transformers.** They can't run in a static page: the weights are hundreds of megabytes and need a GPU or a server.
- **Gaussian processes on all rows.** 36,000 rows is beyond an exact fit, and the kernel approximation above was already worse than trees.
- **Sequence models across windows.** A section has at most 13 windows a term and 8 terms of history, which is too little to learn from. The previous-window inputs already carry that signal.
- **Course and prof as categories in the shipped model.** LightGBM and CatBoost gained 0.3% to 0.7% this way. The browser would need category splits and a code for every course and prof, so it waits until it is tested on top of the quantile models.
