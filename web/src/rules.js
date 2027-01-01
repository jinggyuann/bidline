// Windows, advisory eligibility and strategy notes.
//
// Eligibility is advice only. The exports have no major-to-module list, so nothing
// here may block a prediction: a window that looks closed says so and still answers.
// Strategy figures are the market analyst's findings in reports/market_behaviour.md
// and the window table in reports/data_quality.md.

export const WINDOWS = [
    { rank: 11, name: "Round 1 Window 1", short: "W1", group: "1" },
    { rank: 12, name: "Round 1 Window 2", short: "W2", group: "1" },
    { rank: 21, name: "Round 1A Window 1", short: "W1", group: "1A" },
    { rank: 22, name: "Round 1A Window 2", short: "W2", group: "1A" },
    { rank: 23, name: "Round 1A Window 3", short: "W3", group: "1A" },
    { rank: 31, name: "Round 1B Window 1", short: "W1", group: "1B" },
    { rank: 32, name: "Round 1B Window 2", short: "W2", group: "1B" },
    { rank: 61, name: "Round 2 Window 1", short: "W1", group: "2" },
    { rank: 62, name: "Round 2 Window 2", short: "W2", group: "2" },
    { rank: 63, name: "Round 2 Window 3", short: "W3", group: "2" },
    { rank: 71, name: "Round 2A Window 1", short: "W1", group: "2A" },
    { rank: 72, name: "Round 2A Window 2", short: "W2", group: "2A" },
    { rank: 73, name: "Round 2A Window 3", short: "W3", group: "2A" }
];

export const ROUND_GROUPS = [
    { id: "1", name: "Round 1" },
    { id: "1A", name: "Round 1A" },
    { id: "1B", name: "Round 1B" },
    { id: "2", name: "Round 2" },
    { id: "2A", name: "Round 2A" }
];

// Share of sections that got any bid, from the window table in reports/data_quality.md.
const GOT_BIDS = { 11: 0.88, 12: 0.78, 21: 0.83, 22: 0.71, 23: 0.58, 31: 0.59, 32: 0.49, 61: 0.63, 62: 0.39, 63: 0.25, 71: 0.19, 72: 0.10, 73: 0.05 };

export const SCHOOLS = [
    { id: "SCIS", name: "Computing and Information Systems" },
    { id: "LKCSB", name: "Lee Kong Chian School of Business" },
    { id: "SOA", name: "Accountancy" },
    { id: "SOE", name: "Economics" },
    { id: "SOSS", name: "Social Sciences" },
    { id: "SOL", name: "Law" }
];

const SCHOOL_NAMES = {
    ...Object.fromEntries(SCHOOLS.map((school) => [school.id, school.name])),
    OCC: "Core Curriculum",
    CEC: "Centre for English Communication"
};

export const BUCKET_NAMES = {
    R1W1: "Round 1 Window 1",
    R1W2: "Round 1 Window 2",
    "R1A W1": "Round 1A Window 1",
    "R1A W2": "Round 1A Window 2",
    "R1A W3": "Round 1A Window 3",
    R1B: "Round 1B",
    R2: "Round 2",
    R2A: "Round 2A"
};

// The student's risk levels. Each bid comes straight from the predicted min and
// median. `evidence` names the matching field in bundle.sealed.
export const RISK_LEVELS = [
    { id: "risk", name: "Take a risk", evidence: "at_min", note: "The likely min, and the cheapest option." },
    { id: "balanced", name: "Balanced", evidence: "at_mid", note: "Halfway between the likely min and the likely median." },
    { id: "careful", name: "Play it safe", evidence: "at_median", note: "The likely median." },
    { id: "must", name: "Must have this", evidence: "rated_80", note: "A higher-cost option, above the likely median, for about an 80% chance." }
];

export const DEFAULT_RISK = "balanced";

export function riskLevel(id) {
    return RISK_LEVELS.find((level) => level.id === id) ?? RISK_LEVELS.find((level) => level.id === DEFAULT_RISK);
}

const FLOOR_BID = 10.7;

// The bid for a level. It never sits on the e$10 floor, because that's a legal
// minimum and not a prediction. It also moves off .00 and .01, where clearing
// prices cluster: 31% of them end that way (reports/market_behaviour.md).
export function bidForLevel(id, { min, median, bid80 }) {
    const targets = {
        risk: min,
        balanced: (min + median) / 2,
        careful: median,
        must: Math.max(bid80, median)
    };
    const raw = Math.max(targets[riskLevel(id).id], FLOOR_BID);
    const cents = Math.ceil(raw * 100 - 1e-6) / 100;
    const whole = Math.floor(cents + 1e-6);
    const adjusted = Math.round((cents - whole) * 100) <= 1;
    return { bid: Number((adjusted ? whole + 0.02 : cents).toFixed(2)), adjusted };
}

export function windowOf(rank) {
    return WINDOWS.find((window) => window.rank === Number(rank));
}

export function schoolName(id) {
    return SCHOOL_NAMES[id] ?? id;
}

function isCoreModule(course) {
    return Boolean(course.core) || course.school === "OCC";
}

// Core Modules are treated as open in Round 1A because 77% of them drew bids
// in Round 1A Window 1, although the rules table doesn't list them.
export function roundAccess(settings, course, group) {
    const termOne = settings.termName.endsWith("T1");
    if (settings.year === 1 && termOne && ["1", "1A", "1B"].includes(group)) {
        return { likely: false, reason: "May not be open to you, based on your year" };
    }
    if (group === "1" || group === "1A") {
        const likely = course.school === settings.school || isCoreModule(course);
        return { likely, reason: likely ? "Open to you" : "May not be open to you, based on your school" };
    }
    return { likely: true, reason: "Open to all students" };
}

export function firstLikelyRound(settings, course) {
    return ROUND_GROUPS.find((group) => roundAccess(settings, course, group.id).likely);
}

export function windowAccess(settings, course, rank) {
    return roundAccess(settings, course, windowOf(rank).group);
}

export function roundSummary(settings) {
    const own = settings.school;
    const year1T1 = settings.year === 1 && settings.termName.endsWith("T1");
    const rows = [];
    if (year1T1) {
        rows.push({ round: "Round 1, 1A, 1B", what: "Likely closed to you. Freshmen bid in the protected Freshmen Round for Term 1." });
    } else {
        rows.push({ round: "Round 1", what: `${own} modules and Core Modules.` });
        rows.push({ round: "Round 1A", what: `${own} modules, Core Modules, and modules under your declared majors.` });
        rows.push({ round: "Round 1B", what: "Every SMU module, no restrictions." });
    }
    rows.push({ round: "Round 2, 2A", what: "Every SMU module, no restrictions." });
    return rows;
}

// The analyst's section types, known before Round 1 Window 1 opens.
export function tierOf(lastMedian, lastFill) {
    if (lastMedian === null || lastMedian === undefined) {
        return "new";
    }
    if (lastMedian >= 40) {
        return "hot";
    }
    if (lastMedian >= 25) {
        return "warm";
    }
    return lastFill > 0 ? "mild" : "cold";
}

// Returns the notes that apply to this exact situation, most important first.
export function guidance(context) {
    const { rank, seats, tier, filledLast, r1Median, adjustedBid, cheaper, median } = context;
    const notes = [];
    const earlySource = "Measured on past terms";

    if (rank === 11) {
        if (filledLast && (tier === "hot" || tier === "warm")) {
            const [atMin, plus20, plus30] = tier === "hot" ? [51, 81, 91] : [46, 77, 87];
            notes.push({
                title: "Bidding near the min is reckless here",
                body: `This section ran out of seats last term. In popular sections like that, bidding last term's min won ${atMin}% of the time, 20% above it won ${plus20}%, and 30% above it won ${plus30}%.`,
                source: earlySource,
                action: { label: "Try the likely median", bid: median }
            });
        } else if (tier === "cold") {
            notes.push({
                title: "A low bid is sensible here",
                body: "In quiet sections like this, bids of about e$10.70 to e$11.70 won 85 to 87% of the time, mainly because seats were left over.",
                source: earlySource
            });
        } else if (tier !== "new") {
            notes.push({
                title: "Starting low is reasonable here",
                body: "This section had seats left over last term. In sections like that, bidding last term's min won 69 to 73% of the time, and 10% above it won 78 to 83%.",
                source: earlySource
            });
        }
        notes.push({
            title: "Bid in this window",
            body: "Losing here costs nothing: your e$ comes back and later windows are still ahead."
        });
        if (tier === "hot") {
            notes.push({
                title: "Waiting only suits a section you don't value much",
                body: "On very popular sections, leaving your first bid to Round 2 only pays if the section is worth under about e$61 to you, and to Round 2A under about e$82.",
                source: earlySource
            });
        }
    }

    if (rank === 21) {
        if (seats <= 2 && r1Median >= 40) {
            notes.push({
                title: "With so few seats, the Round 1 median isn't enough",
                body: "In past sections with a median of e$40 or more and only 1 or 2 seats here, bidding the Round 1 median won 32% of the time. 1.25 times it won 66%, 1.5 times won 82%, and twice won 94%.",
                source: earlySource
            });
        } else if (seats >= 5 && !filledLast) {
            notes.push({
                title: "A bid near the min is sensible here",
                body: "In sections with seats left over and 5 or more open here, the Round 1 min won 81% of the time and the Round 1 median won 88%.",
                source: earlySource
            });
        }
    }

    if (cheaper) {
        notes.push({
            title: `Section ${cheaper.section} usually costs less`,
            body: `${cheaper.section} with ${cheaper.instructor} sits about e$${Math.round(cheaper.saving)} lower this window. Take it if the timing suits you.`
        });
    }

    if (GOT_BIDS[rank] < 0.3) {
        notes.push({
            title: "Most sections get no bids this late",
            body: `Only ${Math.round(GOT_BIDS[rank] * 100)}% of sections got any bid in ${windowOf(rank).name} in past terms, so we have little history to go on here.`,
            source: earlySource
        });
    }

    if (rank >= 61) {
        notes.push({
            title: "Late e$10 results mostly mean seats were left over",
            body: "Of late windows with 1 or 2 seats, 74 to 93% had no bidder at all. A low result here usually means nobody wanted the seat, not that somebody got a bargain.",
            source: earlySource
        });
    }

    const main = notes.slice(0, 3);
    if (adjustedBid) {
        main.push({
            title: "Why the bid doesn't end in .00 or .01",
            body: "31% of clearing prices sit on those endings, and ties are settled at random.",
            foot: true
        });
    }
    return main;
}
