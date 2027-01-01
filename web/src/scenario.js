// Builds the `scenario` object that model.js expects from the student's inputs.
//
// Nothing about the current term is known in advance, so every input starts from
// the latest same-type term and is labelled as last year's number. Whatever the
// student enters replaces it. Derivations mirror src/bossbid/features.py:
// _r1_section_results, _previous_window and the course_open block.

export const R1W1 = 11;
export const R1W2 = 12;
export const RANKS = [11, 12, 21, 22, 23, 31, 32, 61, 62, 63, 71, 72, 73];
const NO_BID_VALUE = 10;
const SEATS = 0;
const MIN = 1;
const MEDIAN = 2;
const FILLED = 3;
const AFTER = 4;

function bySectionNumber(sections) {
    return [...sections].sort((a, b) => a.section.localeCompare(b.section, "en", { numeric: true }));
}

// Where this course's section list comes from, best source first:
// the latest same-type term, then the latest term of any type, then nothing.
export function sectionSource(detail, termIndex, termNames) {
    const defaults = detail.targets?.[termIndex]?.defaults;
    if (defaults?.sections?.length) {
        return { kind: "same-type", term: defaults.term, sections: bySectionNumber(defaults.sections) };
    }
    if (!detail.history?.length) {
        return { kind: "none", term: null, sections: [] };
    }
    const latest = Math.max(...detail.history.map((row) => row[0]));
    const bySection = new Map();
    for (const [tidx, rank, section, instructor, seats, after, min, median, capacity] of detail.history) {
        if (tidx !== latest) {
            continue;
        }
        if (!bySection.has(section)) {
            bySection.set(section, { section, instructor, capacity, windows: {} });
        }
        const filled = median !== null && after <= 0 ? 1 : 0;
        bySection.get(section).windows[rank] = [seats, min, median, filled, after];
    }
    return { kind: "other-type", term: termNames[latest], sections: bySectionNumber([...bySection.values()]) };
}

// Does the model have any past results for this course in the target term's lookups?
export function hasHistory(detail, termIndex) {
    const lookups = detail.targets?.[termIndex]?.lookups;
    return Boolean(lookups && (Object.keys(lookups.course ?? {}).length || lookups.course_anchor));
}

export function targetOf(detail, termIndex) {
    const target = detail.targets?.[termIndex];
    return {
        lookups: target?.lookups ?? { course: {}, pair: {}, anchor: {}, course_anchor: null },
        prof: target?.prof ?? {}
    };
}

function r1Of(section) {
    const window = section.windows?.[R1W1];
    if (!window) {
        return null;
    }
    return {
        median: window[MEDIAN] ?? NO_BID_VALUE,
        min: window[MIN] ?? NO_BID_VALUE,
        seats: window[SEATS],
        left: Math.max(window[AFTER], 0)
    };
}

// The section's most recent earlier window, and which window that was.
function previousOf(section, rank) {
    const earlier = Object.keys(section?.windows ?? {}).map(Number).filter((r) => r < rank).sort((a, b) => b - a);
    if (!earlier.length) {
        return null;
    }
    const window = section.windows[earlier[0]];
    return {
        rank: earlier[0],
        filled: window[FILLED],
        min: window[MIN],
        median: window[MEDIAN],
        price: window[FILLED] && window[MIN] !== null ? window[MIN] + 0.01 : null
    };
}

// Everything the source can say about one section in one window.
// Each value here is last year's, and the UI labels it that way.
export function prefill(source, sectionId, rank) {
    const sections = source.sections;
    const section = sections.find((item) => item.section === sectionId) ?? null;
    const atRank = sections.map((item) => ({ item, window: item.windows?.[rank] })).filter((entry) => entry.window);
    const seatsOf = (entry) => Math.max(entry.window[SEATS], 1);
    const own = section?.windows?.[rank] ?? null;

    const result = {
        term: source.term,
        kind: source.kind,
        capacity: section?.capacity ?? null,
        sectionCount: sections.length || 1,
        seats: own ? own[SEATS] : null,
        otherSeats: atRank.filter((entry) => entry.item !== section).reduce((sum, entry) => sum + seatsOf(entry), 0),
        profOtherOpen: section
            ? atRank
                .filter((entry) => entry.item !== section && entry.item.instructor === section.instructor)
                .reduce((sum, entry) => sum + seatsOf(entry), 0)
            : 0,
        r1: null,
        previous: rank === R1W1 ? null : previousOf(section, rank)
    };

    if (rank !== R1W1) {
        result.r1 = section ? r1Of(section) : null;
    }
    return result;
}

const entered = (value) => value !== undefined && value !== null && value !== "" && Number.isFinite(Number(value));

// True when last year's window before this one was Round 1 Window 1, so a Round 1
// Window 1 result the student enters also stands for the previous window.
function lastWindowIsFirst(base) {
    return !base.previous || base.previous.rank === R1W1;
}

// How this prof's Round 1A sections with 2+ seats went, for the Result page.
// Only shown with enough cases to mean something.
const ROUND_1A = [21, 22, 23];
const RECORD_MIN_SEATS = 2;
const RECORD_MIN_WINDOWS = 5;

export function leftoverRecord(history, instructor) {
    if (!instructor) {
        return null;
    }
    const windows = (history ?? []).filter(([, rank, , who, seats]) => who === instructor && ROUND_1A.includes(rank) && seats >= RECORD_MIN_SEATS);
    if (windows.length < RECORD_MIN_WINDOWS) {
        return null;
    }
    const filled = windows.filter(([, , , , , after, , median]) => median !== null && after <= 0);
    const prices = filled.map(([, , , , , , min]) => min).sort((a, b) => a - b);
    const middle = Math.floor(prices.length / 2);
    const typicalMin = !prices.length ? null : prices.length % 2 ? prices[middle] : (prices[middle - 1] + prices[middle]) / 2;
    return { windows: windows.length, filled: filled.length, typicalMin };
}

// Combines last year's numbers with whatever the student has entered.
export function resolve(base, overrides, rank) {
    const seats = entered(overrides.seats) ? Number(overrides.seats) : base.seats ?? 5;
    const resolved = {
        seats,
        courseOpen: entered(overrides.courseOpen) ? Number(overrides.courseOpen) : base.otherSeats + Math.max(seats, 1),
        profOtherOpen: entered(overrides.profOtherOpen) ? Number(overrides.profOtherOpen) : base.profOtherOpen,
        sections: base.sectionCount,
        r1: null,
        previous: null,
        sameTerm: false
    };
    if (rank === R1W1) {
        return resolved;
    }

    const hasR1Entry = entered(overrides.r1Min) || entered(overrides.r1Median);
    const r1Base = base.r1;
    if (hasR1Entry || r1Base) {
        const median = entered(overrides.r1Median)
            ? Number(overrides.r1Median)
            : entered(overrides.r1Min) && !r1Base ? Number(overrides.r1Min) : r1Base?.median;
        const min = entered(overrides.r1Min)
            ? Number(overrides.r1Min)
            : entered(overrides.r1Median) && !r1Base ? Number(overrides.r1Median) : r1Base?.min;
        const r1Seats = entered(overrides.r1Seats) ? Number(overrides.r1Seats) : r1Base?.seats ?? Math.max(seats, 1);
        const left = entered(overrides.r1Left) ? Number(overrides.r1Left) : r1Base?.left ?? 0;
        resolved.r1 = { median, min, seats: r1Seats, left };
    }

    const hasPrevEntry = entered(overrides.prevMin) || entered(overrides.prevMedian);
    const answered = overrides.prevFilled === "yes" || overrides.prevFilled === "no";
    if (hasPrevEntry || answered) {
        const filled = overrides.prevFilled === "yes" ? 1 : overrides.prevFilled === "no" ? 0 : base.previous?.filled ?? 0;
        const min = entered(overrides.prevMin) ? Number(overrides.prevMin) : base.previous?.min ?? null;
        const median = entered(overrides.prevMedian) ? Number(overrides.prevMedian) : base.previous?.median ?? null;
        resolved.previous = { filled, min, median, price: filled && min !== null ? min + 0.01 : null };
    } else if (hasR1Entry && lastWindowIsFirst(base)) {
        const filled = entered(overrides.r1Left) ? Number(overrides.r1Left) <= 0 : Boolean(base.previous?.filled);
        const { min, median } = resolved.r1;
        resolved.previous = { filled: filled ? 1 : 0, min, median, price: filled ? min + 0.01 : null };
    } else {
        resolved.previous = base.previous;
    }

    // Any real result from this term selects the model that trusts them.
    resolved.sameTerm = hasR1Entry || hasPrevEntry;
    return resolved;
}

// The object model.js wants. Round 1 Window 1 has no earlier window to use.
export function toScenario(courseCode, instructor, rank, values) {
    const scenario = {
        course: courseCode,
        instructor: instructor ?? null,
        rank,
        seats: values.seats,
        sections: values.sections,
        course_open: values.courseOpen,
        prof_other_open: values.profOtherOpen,
        same_term: values.sameTerm
    };
    if (rank !== R1W1) {
        if (values.r1) {
            scenario.r1 = values.r1;
        }
        if (values.previous) {
            scenario.previous = { filled: values.previous.filled, price: values.previous.price, min: values.previous.min, median: values.previous.median };
        }
    }
    return scenario;
}

// Inputs that disagree with each other. These warn; they never block.
export function contradictions(values, base, overrides, rank) {
    const notes = [];
    const lastYear = !(overrides.r1Left !== undefined && overrides.r1Left !== "");
    if (rank !== R1W1 && values.r1 && values.r1.left === 0 && values.seats > 0) {
        notes.push(`You entered ${values.seats} ${values.seats === 1 ? "seat" : "seats"} open, but ${lastYear ? "last year " : ""}this section had none left after the first round. Seats can come back, so check BOSS. All the numbers here use ${values.seats}, and they update if you change it.`);
    }
    if (base.capacity && values.seats > base.capacity) {
        notes.push(`${values.seats} seats is more than this section's class size of ${base.capacity}. Check the number in BOSS.`);
    }
    if (values.courseOpen < values.seats) {
        notes.push("Seats across the course can't be fewer than seats in this section.");
    }
    if (values.r1 && values.r1.min > values.r1.median) {
        notes.push("The Round 1 Window 1 min can't be above its median. Check those two numbers.");
    }
    if (values.r1 && values.r1.left > values.r1.seats) {
        notes.push("Round 1 Window 1 can't have more seats left than it had open.");
    }
    return notes;
}

// Round-trips the student's entries through the URL so a result can be reloaded.
export const OVERRIDE_KEYS = [
    "courseOpen", "profOtherOpen", "r1Min", "r1Median", "r1Seats", "r1Left",
    "prevFilled", "prevMin", "prevMedian"
];
