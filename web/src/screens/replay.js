// Replay: choose a bid using only what the model said back then, and only then see
// what happened. Every number is from replay/<term>.json, predicted from earlier terms.

import { createBidChart } from "../bidchart.js";
import { loadReplay, rowsToObjects } from "../data.js";
import { chanceText, h, likelyRange, money, moneyWhole, tableTwin } from "../dom.js";
import { interpolate } from "../model.js";
import { createLive, fadeIn } from "../motion.js";
import { bidForLevel, riskLevel, windowOf } from "../rules.js";

const LEVELS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95];
const LEVEL_KEYS = ["bid_50", "bid_60", "bid_70", "bid_80", "bid_90", "bid_95"];

function indexTerm(raw) {
    const courses = new Map();
    for (const row of rowsToObjects(raw)) {
        if (!courses.has(row.course)) {
            courses.set(row.course, new Map());
        }
        const sections = courses.get(row.course);
        if (!sections.has(row.section)) {
            sections.set(row.section, []);
        }
        sections.get(row.section).push(row);
    }
    for (const sections of courses.values()) {
        for (const rows of sections.values()) {
            rows.sort((a, b) => a.rank - b.rank);
        }
    }
    return courses;
}

const indexed = new Map();

async function termData(termIndex) {
    if (!indexed.has(termIndex)) {
        indexed.set(termIndex, indexTerm(await loadReplay(termIndex)));
    }
    return indexed.get(termIndex);
}

export async function loadReplayRoute(app) {
    const terms = Object.keys(app.bundle.meta.replayTerms).map(Number).sort((a, b) => a - b);
    const term = terms.at(-1);
    return { terms, term, courses: await termData(term) };
}

// The exported row has bids for chances from 50 to 95%, so the chance at any bid is
// read off those points. Below 50% it runs down to the chance of seats being left over.
function chanceReader(row) {
    const bids = LEVEL_KEYS.map((key) => row[key]);
    const xs = [row.bid_50 > 10 ? 10 : 9.99, ...bids, bids.at(-1) * 1.6];
    const ys = [Math.min(0.5, 1 - row.p_fill), ...LEVELS, 0.99];
    return (bid) => interpolate(bid, xs, ys);
}

export function replayScreen(host, app, route, loaded) {
    const { meta, courses: catalogue } = app.bundle;
    const titles = new Map(catalogue.map((course) => [course.code, course.title]));
    const state = { term: loaded.term, data: loaded.courses, course: null, section: null, rank: null };

    function pickDefaults() {
        if (!state.data.has(state.course)) {
            state.course = state.data.has("FNCE101") ? "FNCE101" : [...state.data.keys()].sort()[0];
        }
        const sections = state.data.get(state.course);
        if (!sections.has(state.section)) {
            state.section = [...sections.keys()].sort((a, b) => a.localeCompare(b, "en", { numeric: true }))[0];
        }
        const rows = sections.get(state.section);
        if (!rows.some((row) => row.rank === state.rank)) {
            state.rank = rows[0].rank;
        }
    }

    pickDefaults();

    let revealed = false;
    let row = null;
    let reader = null;
    let chances = null;
    let chart = null;
    let live = null;
    let domain = null;

    const usedText = h("p", { class: "explain explain--wide" });
    const answers = h("dl", { class: "answers answers--three" });
    const outcome = h("div", { class: "outcome", role: "status" });
    const after = h("div");
    const chartSlot = h("div");
    const readout = h("p", { class: "bid-readout" });
    const tryInput = h("input", {
        id: "replay-bid",
        type: "number",
        step: "0.01",
        min: 10,
        inputmode: "decimal",
        onchange: () => {
            live.to({ bid: Math.min(domain[1], Math.max(10, Number(tryInput.value) || 10)) });
        }
    });

    function onFrame(values) {
        chart.update(values, chances, reader);
        readout.textContent = `At ${money(values.bid)} the model gave you about a ${chanceText(reader(values.bid))} chance.`;
        if (document.activeElement !== tryInput) {
            tryInput.value = values.bid.toFixed(2);
        }
    }

    function sectionRows() {
        return state.data.get(state.course).get(state.section);
    }

    function domainFor(rows) {
        const top = Math.max(40, ...rows.flatMap((item) => [item.median * 1.25, item.bid_95 * 1.05, item.actual_min ?? 0, item.actual_median ?? 0]));
        return [10, Math.min(400, Math.ceil(top / 10) * 10)];
    }

    function answer(label, value, note) {
        return h("div", { class: "answer" }, h("dt", { text: label }), h("dd", { class: "answer__value", text: value }), h("dd", { class: "answer__note", text: note }));
    }

    function reset() {
        revealed = false;
        row = sectionRows().find((item) => item.rank === state.rank);
        reader = chanceReader(row);
        const level = riskLevel(app.settings.risk);
        const { bid: start } = bidForLevel(level.id, { min: row.min, median: row.median, bid80: row.bid_80 });
        const earlier = Object.entries(meta.termNames).filter(([index]) => Number(index) < state.term).map(([, name]) => name);
        usedText.textContent = `This is what the model said for ${meta.replayTerms[state.term]}, using only terms up to ${earlier.at(-1)}. ${row.seats} ${row.seats === 1 ? "seat was" : "seats were"} open.`;
        answers.replaceChildren(
            answer("Possible min bid", `about ${moneyWhole(row.min)}`, likelyRange(row.min_lo, row.min_hi)),
            answer("Possible median bid", `about ${moneyWhole(row.median)}`, likelyRange(row.median_lo, row.median_hi)),
            answer(`Suggested bid: ${level.name}`, money(start), level.note)
        );

        chart?.destroy();
        live?.stop();
        chartSlot.replaceChildren();
        domain = domainFor(sectionRows());
        chart = createBidChart(chartSlot, {
            domain,
            label: "Your bid for this replay",
            onBid: (bid) => {
                if (!revealed) {
                    live.set({ bid });
                }
            }
        });
        chances = chart.bids.map((bid) => reader(bid));
        const initial = { minMid: row.min, medMid: row.median, bid: Math.min(domain[1], start) };
        live = createLive(initial, onFrame);
        onFrame(initial);

        tryInput.disabled = false;
        outcome.replaceChildren(
            h("p", { class: "outcome__prompt", text: "Set the bid you would have placed, then see what happened." }),
            h("button", { class: "button", type: "button", text: "Show what happened", onclick: reveal })
        );
        after.replaceChildren();
    }

    function verdict(bid) {
        if (row.actual_min === null) {
            return "Nobody bid, so any legal bid would have won";
        }
        if (!row.filled) {
            return `Seats were left over, so you would have won and paid ${money(bid)}`;
        }
        return bid >= row.price_needed
            ? `You would have won, paying ${money(bid - row.actual_min)} more than the min`
            : `You would have lost by ${money(row.price_needed - bid)}`;
    }

    function reveal() {
        revealed = true;
        const bid = live.current.bid;
        const hadBids = row.actual_min !== null;
        chart.showActuals({ min: row.actual_min, median: row.actual_median });
        chart.lock(true);
        tryInput.disabled = true;
        const inside = hadBids && row.actual_min >= row.min_lo && row.actual_min <= row.min_hi;
        // replaceChildren would print a null as text, so absent parts are filtered out.
        outcome.replaceChildren(...[
            h("h2", { class: "outcome__head", tabindex: "-1", text: verdict(bid) }),
            hadBids ? h("p", { class: inside ? "verdict" : "verdict verdict--miss", text: inside
                ? `The min bid was ${moneyWhole(row.actual_min)} and the median was ${moneyWhole(row.actual_median)}. The min landed inside the likely range.`
                : `The min bid was ${moneyWhole(row.actual_min)} and the median was ${moneyWhole(row.actual_median)}. The min landed outside the likely range, so the model missed.` }) : null,
            !hadBids || !row.filled ? h("p", { class: "verdict", text: "A low result like this means seats were left over, not that someone got a bargain." }) : null,
            h("button", {
                class: "link",
                type: "button",
                text: "Try this replay again",
                onclick: () => {
                    reset();
                    chart.focus();
                }
            })
        ].filter(Boolean));
        outcome.querySelector(".outcome__head").focus({ preventScroll: true });

        const rows = sectionRows();
        const priced = rows.filter((item) => item.actual_min !== null);
        const held = priced.filter((item) => item.actual_min >= item.min_lo && item.actual_min <= item.min_hi).length;
        after.replaceChildren(h("section", { class: "section" },
            h("h2", { class: "heading heading--large", text: priced.length ? `Every window that term: the range held in ${held} of ${priced.length}` : "No window had any bids that term" }),
            h("div", { class: "table-scroll", tabindex: "0", role: "region", "aria-label": "Every window that term" },
                h("table", { class: "plain plain--data" },
                    h("thead", {}, h("tr", {},
                        h("th", { scope: "col", text: "Window" }),
                        h("th", { scope: "col", class: "num", text: "Likely min, low end" }),
                        h("th", { scope: "col", class: "num", text: "Likely min, high end" }),
                        h("th", { scope: "col", class: "num", text: "Actual min bid" }),
                        h("th", { scope: "col", text: "Inside the range?" })
                    )),
                    h("tbody", {}, rows.map((item) => {
                        const noBids = item.actual_min === null;
                        const ok = !noBids && item.actual_min >= item.min_lo && item.actual_min <= item.min_hi;
                        return h("tr", { class: item.rank === state.rank ? "is-suggested" : null },
                            h("th", { scope: "row", text: windowOf(item.rank).name }),
                            h("td", { class: "num", text: moneyWhole(item.min_lo) }),
                            h("td", { class: "num", text: moneyWhole(item.min_hi) }),
                            h("td", { class: "num", text: noBids ? "No bids" : moneyWhole(item.actual_min) }),
                            h("td", { class: !noBids && !ok ? "cell-miss" : null, text: noBids ? "No bids" : ok ? "Yes" : "No, a miss" })
                        );
                    }))
                )
            )
        ));
        fadeIn(outcome);
    }

    function courseOptions() {
        return [...state.data.keys()].sort().map((code) => h("option", {
            value: code,
            selected: code === state.course,
            text: `${code} ${titles.get(code) ?? ""}`.trim()
        }));
    }

    function sectionOptions() {
        return [...state.data.get(state.course).entries()]
            .sort(([a], [b]) => a.localeCompare(b, "en", { numeric: true }))
            .map(([id, rows]) => h("option", {
                value: id,
                selected: id === state.section,
                text: `${id} ${rows[0].instructor ?? "Instructor not listed"}`
            }));
    }

    function windowOptions() {
        return sectionRows().map((item) => h("option", {
            value: item.rank,
            selected: item.rank === state.rank,
            text: windowOf(item.rank)?.name ?? `Window ${item.rank}`
        }));
    }

    const courseSelect = h("select", { id: "rp-course", onchange: (event) => { state.course = event.target.value; refresh(); } });
    const sectionSelect = h("select", { id: "rp-section", onchange: (event) => { state.section = event.target.value; refresh(); } });
    const windowSelect = h("select", { id: "rp-window", onchange: (event) => { state.rank = Number(event.target.value); refresh(); } });

    function refresh() {
        pickDefaults();
        courseSelect.replaceChildren(...courseOptions());
        sectionSelect.replaceChildren(...sectionOptions());
        windowSelect.replaceChildren(...windowOptions());
        reset();
    }

    const controls = h("div", { class: "controls controls--row" },
        h("div", {},
            h("label", { class: "field-label", for: "rp-term", text: "Past term" }),
            h("select", {
                id: "rp-term",
                onchange: async (event) => {
                    state.term = Number(event.target.value);
                    outcome.classList.add("is-loading");
                    state.data = await termData(state.term);
                    outcome.classList.remove("is-loading");
                    refresh();
                }
            }, loaded.terms.map((term) => h("option", { value: term, selected: term === state.term, text: meta.replayTerms[term] })))
        ),
        h("div", {}, h("label", { class: "field-label", for: "rp-course", text: "Course" }), courseSelect),
        h("div", {}, h("label", { class: "field-label", for: "rp-section", text: "Section" }), sectionSelect),
        h("div", {}, h("label", { class: "field-label", for: "rp-window", text: "Window" }), windowSelect)
    );

    host.append(h("div", { class: "page page--result" },
        h("section", {},
            h("h1", { class: "title", text: "Replay a past term" }),
            h("p", { class: "lede lede--wide", text: "See what we would have told you back then, choose your bid, then find out what really happened." }),
            controls
        ),
        h("section", { class: "section" },
            usedText,
            answers
        ),
        h("section", { class: "section" },
            h("h2", { class: "heading heading--large", text: "Choose your bid" }),
            chartSlot,
            h("div", { class: "try-row" },
                readout,
                h("div", { class: "try" },
                    h("label", { for: "replay-bid", text: "Your bid" }),
                    h("span", { class: "try__prefix", text: "e$" }),
                    tryInput
                )
            ),
            outcome
        ),
        after
    ));

    refresh();

    return () => {
        live?.stop();
        chart?.destroy();
    };
}
