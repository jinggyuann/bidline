# Improvement ideas to test

Each idea is tested by replaying past terms. Keep it only if it helps on later terms than it was learned from, and record the result in `reports/benchmarks.md`, including failures.

## Use more of the data we already have

1. **Exchange results as Round 2 signals.** They are published before Round 2 opens and show same-term demand. Freshmen windows are excluded from all analysis.
2. **Eligibility.** Add Core Module status, and the change in bidder pool when Round 1B opens to all schools.
3. **Seats held back and released.** Estimate remaining demand from capacity minus enrolment at the previous window.
4. **Prof history across courses.** Give a new course-prof pairing a starting point from the prof's other courses.
5. **New profs and new courses.** Borrow from similar sections: same school, size and course level.
6. **Course renames.** Link old and new course codes so history isn't lost.

## Model the market better

7. **Predict min and median together,** through the gap between them, so ranges stay consistent.
8. **Spread by section type.** Narrow ranges where prices are stable and widen them where they aren't.
9. **Market mood.** Measure each term's price shift from bid data and update it as windows finish.
10. **Seasons.** Separate Term 1 and Term 2 patterns, and courses offered in only one term a year.
11. **Sniping and drops.** Model seats reappearing, and when late windows go cheap or expensive.
12. **Window structure changes.** Pool windows by stage so a change like the 2024-25 one doesn't break history.

## Machine learning

13. **Quantile gradient boosting** for the range ends. This differs from the brief's earlier attempt, which predicted win or lose over a bid grid.
14. **Blending** statistical and machine-learning models, with blend weights learned on earlier terms.

## Getting better as data grows

15. **Learning curve.** Train on 1, 2, 3 and more terms, and measure how error falls. This shows how much a new term is worth and where improvement flattens out.
16. **Automatic relearning.** Each new export re-learns corrections, calibration and blend weights through the walk-forward loop.
17. **Updating within a term.** Let a student enter each window's published results so predictions sharpen as bidding goes on.
18. **Older exports.** SMU's Overall BOSS Results keeps about five years, so earlier terms may be downloadable. Check whether pre-2022 terms behave similarly before using them.

## Tested: tighter ranges

On development terms, ranges were equal-tailed, so sections priced near e$10 held 90% when 80% was the target.

- **Shortest range:** kept. The average min range fell from e$28.6 to e$22.7 wide and the median from e$29.0 to e$25.0, and both still held about 78% of the time.
- **Separate error patterns by price level:** dropped. It made no difference.
- **Asking for less certainty:** a 70% range averages e$13–31 for the min, and a 60% range e$14–28, but they miss far more often. The app stays at about 8 in 10.

## Tested: published methods, November 2026

`reports/method_trials.md` has every result. Kept: other-term and department history, previous-window median, a larger tree blend, quantile widths, the min at the middle of its error pattern, and a separate model for sections with no results entered.

## Next, biggest first

1. **Part-finished terms.** Let `make update` read an export that covers only the windows so far, so every later window uses real results without typing. Today it treats the newest term as complete.
2. **Round 1 Window 2 data.** It has no data after 2023-24, so 2026-27 T2 results would help that window most.
3. **Seats across the course.** The app still fills these from last year unless entered. Their effect on range honesty hasn't been measured.
4. **Older exports.** Worth using only if pre-2022 terms behave like recent ones. Error stopped improving after about 3 terms of history, so expect gains mainly for rare courses.
