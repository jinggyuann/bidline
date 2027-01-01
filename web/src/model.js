// Browser version of the bid model. It reproduces src/bossbid/model.py and
// export.scenario_features exactly; tests/test_parity.py enforces that.

const LEVEL_COUNT = 201;
const LEVELS = Array.from({ length: LEVEL_COUNT }, (_, index) => index / (LEVEL_COUNT - 1));
const WINDOW_GROUP = {
    11: "R1 W1",
    12: "R1 W2+",
    21: "R1A W1",
    22: "R1A W2",
    23: "R1A W3",
    31: "R1B W1",
    32: "R1B W2",
    61: "R2 W1",
    62: "R2 W2+",
    63: "R2 W2+",
    71: "R2A",
    72: "R2A",
    73: "R2A",
};
const BUCKET = {
    11: "R1W1",
    12: "R1W2",
    21: "R1A W1",
    22: "R1A W2",
    23: "R1A W3",
    31: "R1B",
    32: "R1B",
    61: "R2",
    62: "R2",
    63: "R2",
    71: "R2A",
    72: "R2A",
    73: "R2A",
};
const R1W1 = 11;
const RANGE_STEPS = 41;
const LIKELY_RANGE = 0.8;

const isMissing = (value) => value === null || value === undefined || Number.isNaN(value);
const clamp = (value, low, high) => Math.min(Math.max(value, low), high);

// Matches numpy.interp, including its treatment of values outside the range.
export function interpolate(value, xs, ys, left = ys[0], right = ys[ys.length - 1]) {
    if (value < xs[0]) {
        return left;
    }
    if (value > xs[xs.length - 1]) {
        return right;
    }
    let low = 0;
    let high = xs.length - 1;
    while (high - low > 1) {
        const middle = (low + high) >> 1;
        if (xs[middle] <= value) {
            low = middle;
        } else {
            high = middle;
        }
    }
    if (value === xs[high]) {
        return ys[high];
    }
    const span = xs[high] - xs[low];
    return span === 0 ? ys[low] : ys[low] + ((ys[high] - ys[low]) * (value - xs[low])) / span;
}

export function scenarioFeatures(scenario, lookups, prof, target, meta) {
    const rank = scenario.rank;
    const isR1 = rank === R1W1;
    const group = WINDOW_GROUP[rank];
    const instructor = scenario.instructor ?? null;
    const seatsSeen = Math.max(scenario.seats, 0);
    const seats = Math.max(seatsSeen, 1);
    const row = { window_rank: rank, course: scenario.course, bucket: BUCKET[rank] };

    row.log_seats = Math.log(seats);
    row.one_seat = seats === 1 ? 1 : 0;
    row.two_seats = seats === 2 ? 1 : 0;
    row.few_seats = seats >= 3 && seats <= 4 ? 1 : 0;
    const roundTwo = rank >= 60 ? 1 : 0;
    row.one_seat_r2 = row.one_seat * roundTwo;
    row.two_seats_r2 = row.two_seats * roundTwo;
    row.seat_le3 = seats <= 3 ? 1 : 0;
    row.zero_at_open = seatsSeen <= 0 ? 1 : 0;
    row.core_module = scenario.course.startsWith("COR") ? 1 : 0;
    row.open_to_all = rank >= 31 ? 1 : 0;
    row.core_before_open = row.core_module * (1 - row.open_to_all);

    const courseOpen = Math.max(scenario.course_open || seats, seats);
    const profOther = Math.max(scenario.prof_other_open || 0, 0);
    row.log_course_open = Math.log1p(courseOpen);
    row.log_prof_other_open = Math.log1p(profOther);
    row.seat_share = seats / Math.max(courseOpen, 1);
    row.log_sections = Math.log(Math.max(scenario.sections || 1, 1));

    const r1 = isR1 ? null : (scenario.r1 ?? null);
    row.has_r1 = r1 ? 1 : 0;
    row.log_r1_median = r1 ? Math.log(r1.median) : NaN;
    row.log_r1_min = r1 ? Math.log(r1.min) : NaN;
    row.r1_left_share = r1 ? clamp(r1.left / Math.max(r1.seats, 1), 0, 1) : NaN;

    const pair = instructor ? lookups.pair[instructor]?.[group] : null;
    const course = lookups.course[group];
    const pick = (key) => {
        let value = pair ? pair[key] : null;
        if (isMissing(value)) {
            value = course ? course[key] : null;
        }
        return isMissing(value) ? NaN : value;
    };
    row.h_log_clearing = pick("lc");
    row.h_log_min = pick("lmin");
    row.h_log_median = pick("lmed");
    row.h_fill = pick("fill");
    row.h_missing = Number.isNaN(row.h_log_clearing) ? 1 : 0;
    const gap = row.h_log_median - row.h_log_min;
    row.h_gap = Number.isNaN(gap) ? NaN : Math.max(gap, 0);
    row.h_prof_log_clearing = instructor ? (prof?.[instructor]?.[group] ?? NaN) : NaN;
    row.h_other_log_median = lookups.other?.[group] ?? NaN;
    row.h_dept_log_median = lookups.dept?.[group] ?? NaN;

    const previous = isR1 ? null : (scenario.previous ?? null);
    row.prev_had_seats = previous ? 1 : 0;
    row.prev_filled = previous ? Number(previous.filled) : NaN;
    row.prev_log_clearing = previous?.price ? Math.log(previous.price) : NaN;
    row.prev_log_min = previous?.min ? Math.log(previous.min) : NaN;
    row.prev_log_median = previous?.median ? Math.log(previous.median) : NaN;
    const previousGap = row.prev_log_median - row.prev_log_min;
    row.prev_gap = Number.isNaN(previousGap) ? NaN : Math.max(previousGap, 0);

    let anchor = instructor ? (lookups.anchor[instructor] ?? null) : null;
    let level = anchor ? 0 : 1;
    if (!anchor) {
        anchor = lookups.course_anchor ?? null;
    }
    if (!anchor) {
        level = 2;
    }
    row.anchor_level = level;
    row.log_anchor_median = anchor ? Math.log(anchor[0]) : NaN;
    row.log_anchor_min = anchor ? Math.log(anchor[1]) : NaN;
    row.anchor_gap = anchor ? Math.max(row.log_anchor_median - row.log_anchor_min, 0) : NaN;
    row.anchor_x_seats = row.log_anchor_median * row.log_seats;
    const left = (instructor ? lookups.left?.[instructor] : null) ?? lookups.course_left ?? [NaN, NaN];
    row.h_left_fill = left[0] ?? NaN;
    row.h_left_log_clearing = left[1] ?? NaN;
    row.blind = !isR1 && !scenario.same_term;
    const known = r1 && !row.blind ? r1.median : anchor ? anchor[0] : NaN;
    row.popular = known >= meta.popularMedian ? 1 : 0;
    row.t2 = target % 2 === 1 ? 1 : 0;
    row.tidx = target;
    for (const name of meta.windowGroups) {
        row[`group_${name}`] = group === name ? 1 : 0;
    }
    return row;
}

function design(family, row) {
    const raw = family.columns.map((column, index) => {
        const value = row[column];
        return isMissing(value) ? family.medians[index] : value;
    });
    for (const index of family.missing) {
        raw.push(isMissing(row[family.columns[index]]) ? 1 : 0);
    }
    return raw.map((value, index) => (value - family.mean[index]) / family.std[index]);
}

function linear(weights, vector) {
    return weights.coef.reduce((total, coefficient, index) => total + coefficient * vector[index], weights.intercept);
}

function spreadOf(spread, row, level) {
    if (!spread) {
        return 1;
    }
    const values = [row.log_seats, row.one_seat, row.seat_le3, level, row.popular];
    const scaled = values.map((value, index) => (value - spread.mean[index]) / spread.std[index]);
    return Math.exp(0.5 * linear(spread.weights, scaled));
}

// A child below zero is a leaf: -1 is leaf 0. `cuts` is the family's list of
// thresholds, and each branch holds a position in it.
function boosted(booster, vector, cuts) {
    let total = booster.baseline;
    for (const tree of booster.trees) {
        let node = tree.f.length ? 0 : -1;
        while (node >= 0) {
            node = vector[tree.f[node]] <= cuts[tree.t[node]] ? tree.l[node] : tree.r[node];
        }
        total += tree.v[-node - 1];
    }
    return total;
}

// One price's distribution: the log price at each modelled level, lowest first,
// with ends added so the curve covers every level from 0 to 1.
function levelCurve(boosters, vector, cuts, meta, cap = null) {
    const values = boosters.map((booster) => boosted(booster, vector, cuts)).sort((a, b) => a - b);
    const capped = cap ? values.map((value, index) => Math.min(value, cap[index])) : values;
    const last = capped.length - 1;
    const low = capped[0] - meta.tailStretch * (capped[1] - capped[0]);
    const high = capped[last] + meta.tailStretch * (capped[last] - capped[last - 1]);
    return { inner: capped, levels: [0, ...meta.quantileLevels, 1], values: [low, ...capped, high] };
}

function stageOf(rank) {
    if (rank === R1W1) {
        return "r1w1";
    }
    return rank < 60 ? "round1" : "round2";
}

const logit = (value) => {
    const clipped = clamp(value, 1e-4, 1 - 1e-4);
    return Math.log(clipped / (1 - clipped));
};

// A window with no clearing prices of its own borrows Round 1A Window 1's pattern.
const grid = (calibration, name, bucket) => calibration[name][bucket] ?? (name === "clear" ? calibration.clear["R1A W1"] : undefined);

export function predict(bundle, row) {
    const { meta, models } = bundle;
    const isR1 = row.window_rank === R1W1;
    const family = isR1 ? models.r1 : row.blind ? models.blind : models.later;
    const calibration = row.blind ? bundle.calibrationBlind : bundle.calibration;
    const vector = design(family, row);

    // The chance the section fills: a logistic model and boosted trees, averaged as log-odds.
    const linearFill = 1 / (1 + Math.exp(-linear(family.fill[stageOf(row.window_rank)], vector)));
    const treeFill = 1 / (1 + Math.exp(-boosted(family.fill_trees, vector, family.cuts)));
    const weight = meta.fillTrees;
    const rawFill = 1 / (1 + Math.exp(-((1 - weight) * logit(linearFill) + weight * logit(treeFill))));

    const ridgeClear = linear(family.clearing, vector);
    const sigClear = spreadOf(family.clearing_spread, row, ridgeClear);
    const blend = meta.ridgeBlend;
    const muClear = blend * ridgeClear + (1 - blend) * boosted(family.booster, vector, family.cuts);

    // A section's min can't be above its median, so neither can any level of it.
    const median = levelCurve(family.levels.median, vector, family.cuts, meta);
    const min = levelCurve(family.levels.min, vector, family.cuts, meta, median.inner);

    const platt = calibration.platt[row.bucket];
    const fill = platt ? 1 / (1 + Math.exp(-(platt[0] + platt[1] * logit(rawFill)))) : rawFill;
    const segment = `${row.popular === 1 ? "popular" : "ordinary"}|${fill >= 0.5 ? "contested" : "open"}`;

    return {
        blind: row.blind,
        bucket: row.bucket,
        segment,
        fill,
        muClear,
        sigClear,
        floor: meta.floor,
        clearGrid: grid(calibration, "clear", row.bucket),
        curves: {
            median: { ...median, map: grid(calibration, "median", row.bucket) },
            min: { ...min, map: grid(calibration, "min", row.bucket) },
        },
    };
}

export function winChance(result, bid) {
    const score = (Math.log(bid) - result.muClear) / result.sigClear;
    const nudged = result.clearGrid.map((value, index) => value + index * 1e-9);
    const below = interpolate(score, nudged, LEVELS, 0, 1);
    return 1 - result.fill + result.fill * below;
}

export function bidForChance(result, target) {
    const needed = (target - (1 - result.fill)) / Math.max(result.fill, 1e-6);
    if (needed <= 0) {
        return result.floor;
    }
    const score = interpolate(clamp(needed, 0, 1), LEVELS, result.clearGrid);
    const bid = Math.exp(result.muClear + result.sigClear * score) + 0.01;
    const cents = Math.ceil(Math.round(bid * 100 * 1e6) / 1e6) / 100;
    return Math.max(cents, result.floor);
}

// A price in e$ at a level of its distribution, from 0 to 1. `map` holds the
// level each stated level really was in earlier terms.
export function priceAt(result, name, level) {
    const curve = result.curves[name];
    const raw = interpolate(interpolate(level, LEVELS, curve.map), curve.levels, curve.values);
    return Math.max(Math.exp(raw), result.floor);
}

// The middle of the distribution. The min can't pass the median.
export function typical(result, name) {
    const median = priceAt(result, "median", 0.5);
    return name === "min" ? Math.min(priceAt(result, "min", 0.5), median) : median;
}

// The narrowest range in e$ that still covers `coverage`, found by sliding along
// the distribution. A cheap section then runs from e$10 up to its coverage level.
export function priceRange(result, name, coverage) {
    const tail = 1 - coverage;
    // A range wider than the likely range always contains it.
    const inner = coverage > LIKELY_RANGE + 1e-9 ? priceRange(result, name, LIKELY_RANGE) : null;
    let best = null;
    for (let step = 0; step < RANGE_STEPS; step += 1) {
        const start = (tail * step) / (RANGE_STEPS - 1);
        const low = priceAt(result, name, start);
        const high = priceAt(result, name, start + coverage);
        if (inner && (low > inner[0] + 1e-9 || high < inner[1] - 1e-9)) {
            continue;
        }
        if (best === null || high - low < best[1] - best[0]) {
            best = [low, high];
        }
    }
    return best;
}
