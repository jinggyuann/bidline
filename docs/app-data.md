# App data guide

`make export` writes these files to `web/public/data/`. Load them with `fetch`.

## `bundle.json` (0.8 MB, load at start)

- `meta`: `trainedThrough`, `targets` (term index to name, such as `"9": "2026-27 T2"`), `replayTerms`, `termNames`, and model constants.
- `models`, `calibration`: pass the whole bundle to `predict()`.
- `courses`: a list of `{code, title, school, sections, instructors, core, t1, t2}` for search.
- `benchmarks`: development accuracy. `subsets`, `windows`, `contested_windows` and `terms` hold win rates at the predicted min, halfway and predicted median, rated 80/90/95% bids, range coverage, and typical misses.
- `sealed`: the same shape, for the unseen 2026-27 T1 test.

## `courses/<code>.json` (load on demand)

- `profile`: the entry from `courses`.
- `instructors`: names who have taught it.
- `history`: rows of `[tidx, window_rank, section, instructor, seats, after_vacancy, min_bid, median_bid, capacity]`. Bids are `null` when nobody bid.
- `targets[<term index>]`:
    - `lookups` and `prof`: pass to `scenarioFeatures()`.
    - `defaults`: the latest same-type term's sections, to prefill inputs. Label them clearly as last year's numbers. `windows[<rank>]` is `[seats, min, median, filled, after_vacancy]`.

## `replay/<term index>.json` (load on demand)

`columns` names each value in `rows`. Each row is one section-window predicted using earlier terms only: predicted fill, min and median with 80% ranges, bids rated 50–95%, then the actual min, median, price needed and whether it filled. Filter by `course`.

## Using the model

```js
import { bidForChance, predict, priceRange, scenarioFeatures, typical, winChance } from "./model.js";

const row = scenarioFeatures(scenario, target.lookups, target.prof, termIndex, bundle.meta);
const result = predict(bundle, row);
winChance(result, 42.5);
bidForChance(result, 0.8);
typical(result, "min");
priceRange(result, "median", 0.8);
```

`scenario`:

```js
{
    course: "FNCE101",
    instructor: "CHIRAPHOL NEW CHIYACHANTANA",  // or null
    rank: 21,                                    // window
    seats: 16,                                   // seats open now
    sections: 12,                                // sections in the course
    course_open: 40,                             // seats open across the course
    prof_other_open: 8,                          // seats open in the prof's other sections
    // Everything below is left out for Round 1 Window 1.
    r1: { median, min, left, seats, course_hot, course_left_share, prof_hot },
    previous: { filled, price, min },            // this section's last window with seats
    course_previous: { unfilled, top },          // the course's last window
}
```

Window ranks: 11 R1W1; 21, 22, 23 R1A; 31, 32 R1B; 61, 62, 63 R2; 71, 72, 73 R2A.

`fill` in the result is used internally for win chance. Don't show an "e$10 and get in" panel.
