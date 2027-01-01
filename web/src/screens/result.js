// Result. Four plain answers first, then one chart and one table, then the evidence.
// Every figure comes from model.js. While values move, the page blends between two
// real results and lands exactly on the new one.

import * as Charts from "../charts.js";
import { createBidChart } from "../bidchart.js";
import { loadComparables, loadCourse, loadModels } from "../data.js";
import { chanceText, h, money, likelyRange, moneyWhole, shortTerm, tableTwin } from "../dom.js";
import { bidForChance, predict, priceRange, scenarioFeatures, typical, winChance } from "../model.js";
import { createLive } from "../motion.js";
import { BUCKET_NAMES, RISK_LEVELS, WINDOWS, bidForLevel, guidance, riskLevel, tierOf, windowAccess, windowOf } from "../rules.js";
import {
    OVERRIDE_KEYS, R1W1, R1W2, RANKS, contradictions, hasHistory, leftoverRecord, prefill, resolve, sectionSource, targetOf, toScenario
} from "../scenario.js";
import { stepper } from "./choose.js";

const RANGE_COVERAGE = 0.8;

export async function loadResultRoute(app, route) {
    const code = route.query.get("c");
    const course = app.bundle.courses.find((item) => item.code === code);
    if (!course) {
        throw new Error(code ? `There is no course ${code} in the data.` : "Choose a course first.");
    }
    const [detail] = await Promise.all([loadCourse(code), loadModels(app.bundle)]);
    return { course, detail };
}

// The bid for a risk level, from the predicted min and median of this result.
export function suggestBid(result, levelId) {
    return bidForLevel(levelId, {
        min: typical(result, "min"),
        median: typical(result, "median"),
        bid80: bidForChance(result, 0.8)
    });
}

function readings(result, bid) {
    const [minLo, minHi] = priceRange(result, "min", RANGE_COVERAGE);
    const [medLo, medHi] = priceRange(result, "median", RANGE_COVERAGE);
    return { minLo, minMid: typical(result, "min"), minHi, medLo, medMid: typical(result, "median"), medHi, suggested: bid };
}

function blend(from, to, mix) {
    return from + (to - from) * mix;
}

// One way of saying how often a bid loses, so the warning and the table agree.
function lossPhrase(chance) {
    const loses = 1 - chance;
    if (loses >= 0.45 && loses <= 0.55) {
        return "about half the time";
    }
    const inTen = Math.round(loses * 10);
    return inTen === 0 ? "rarely" : `about ${inTen} in 10 times`;
}

function middle(values) {
    const sorted = [...values].sort((a, b) => a - b);
    return sorted[Math.floor((sorted.length - 1) / 2)];
}

export function resultScreen(host, app, route, loaded) {
    const { bundle } = app;
    const { meta } = bundle;
    const { course, detail } = loaded;
    const query = route.query;

    let termIndex = Number(query.get("t")) || app.settings.termIndex;
    const sectionId = query.get("s") || null;
    let rank = RANKS.includes(Number(query.get("w"))) ? Number(query.get("w")) : R1W1;
    const overrides = {};
    if (query.has("n")) {
        overrides.seats = query.get("n");
    }
    for (const key of OVERRIDE_KEYS) {
        if (query.has(key)) {
            overrides[key] = query.get(key);
        }
    }

    let source = sectionSource(detail, termIndex, meta.termNames);
    const section = source.sections.find((item) => item.section === sectionId) ?? null;
    const instructor = query.has("i") ? (query.get("i") || null) : section?.instructor ?? null;

    let target = targetOf(detail, termIndex);
    let base = null;
    let values = null;
    let result = null;
    let suggestion = null;
    let riskId = riskLevel(app.settings.risk).id;
    let cases = null;
    let casesKey = null;

    function run(scenario) {
        return predict(bundle, scenarioFeatures(scenario, target.lookups, target.prof, termIndex, meta));
    }

    function compute() {
        base = prefill(source, section?.section ?? null, rank);
        values = resolve(base, overrides, rank);
        result = run(toScenario(course.code, instructor, rank, values));
        suggestion = suggestBid(result, riskId);
    }

    compute();

    // The chart's scale holds still for this section, so input moves the marks.
    function domainFor() {
        let top = 40;
        for (const candidate of RANKS) {
            const start = prefill(source, section?.section ?? null, candidate);
            const seats = candidate === rank ? values.seats : start.seats ?? values.seats;
            const check = run(toScenario(course.code, instructor, candidate, resolve(start, { seats }, candidate)));
            top = Math.max(top, typical(check, "median") * 1.25);
        }
        top = Math.max(top, bidForChance(result, 0.8) * 1.15);
        return [10, Math.min(400, Math.ceil(top / 10) * 10)];
    }

    const domain = domainFor();

    let fromResult = result;
    let toResult = result;

    function chanceAt(bid) {
        return blend(winChance(fromResult, bid), winChance(toResult, bid), live.current.mix);
    }

    let userMoved = false;
    const answerParts = {
        minValue: h("dd", { class: "answer__value" }),
        minNote: h("dd", { class: "answer__note" }),
        medValue: h("dd", { class: "answer__value" }),
        medNote: h("dd", { class: "answer__note" }),
        bidValue: h("mark", { class: "answer__mark" }),
        bidLabel: h("dt"),
        bidNote: h("dd", { class: "answer__note" }),
        chanceValue: h("dd", { class: "answer__value" }),
        chanceNote: h("dd", { class: "answer__note" })
    };

    const warningHost = h("div");
    const changed = h("p", { class: "changed", role: "status" });
    const flagsHost = h("ul", { class: "flags" });
    const warnHost = h("div", { class: "warns", role: "alert" });
    const accessLine = h("p", { class: "access-line" });
    const readout = h("p", { class: "bid-readout" });
    const tryInput = h("input", {
        type: "number",
        step: "0.01",
        min: 10,
        id: "try-bid",
        inputmode: "decimal",
        onchange: () => {
            const value = Number(tryInput.value) || 0;
            if (value < 10 || value > domain[1]) {
                changed.textContent = value < 10
                    ? "The lowest bid BOSS allows is e$10.00, so your bid moved there."
                    : `This chart stops at e$${domain[1]}, so your bid moved there.`;
            }
            const bid = Math.min(domain[1], Math.max(10, value));
            tryInput.value = bid.toFixed(2);
            moveBid(bid, { animate: true });
        }
    });
    const resetButton = h("button", {
        class: "link",
        type: "button",
        text: "Back to suggested bid",
        hidden: true,
        onclick: () => {
            userMoved = false;
            // The box skips updates while focused, so it's set directly here.
            tryInput.value = suggestion.bid.toFixed(2);
            tryInput.focus();
            resetButton.hidden = true;
            moveBid(suggestion.bid, { animate: true, keepFlag: true });
        }
    });

    const chartExplain = h("p", { class: "explain explain--wide" });
    const tableBody = h("tbody");
    const evidenceLine = h("p", { class: "evidence" });
    const closenessLine = h("p", { class: "definition" });
    const tipsHost = h("div", { class: "notes" });
    const inputsHost = h("div");
    const proofHost = h("div", { class: "proof" });
    const sectionsHost = h("div");
    const chartHost = h("div");
    let bars = null;
    let stopProof = [];

    const chart = createBidChart(chartHost, {
        domain,
        label: "Your bid. Drag or use the arrow keys",
        onBid: (bid) => moveBid(bid)
    });

    let fromCurve = chart.bids.map((bid) => winChance(result, bid));
    let toCurve = fromCurve;

    function onFrame(state) {
        const chances = toCurve.map((value, index) => blend(fromCurve[index], value, state.mix));
        chart.update(state, chances, chanceAt);
        const errors = toResult.blind ? meta.chanceErrorBlind : meta.chanceError;
        const error = Math.round(errors[toResult.bucket] ?? 0);
        answerParts.minValue.textContent = `about ${moneyWhole(state.minMid)}`;
        answerParts.minNote.textContent = likelyRange(state.minLo, state.minHi);
        answerParts.medValue.textContent = `about ${moneyWhole(state.medMid)}`;
        answerParts.medNote.textContent = likelyRange(state.medLo, state.medHi);
        answerParts.bidValue.textContent = money(state.suggested);
        answerParts.chanceValue.textContent = `about ${chanceText(chanceAt(state.suggested))}`;
        answerParts.chanceNote.textContent = `at this bid. In this window it could be ${error} points higher or lower.`;

        const chance = chanceAt(state.bid);
        const share = Math.round((state.bid / Math.max(app.settings.budget, 1)) * 100);
        readout.textContent = `At ${money(state.bid)} you have about a ${chanceText(chance)} chance of getting in. ${share > 100 ? `That's more than your e$${app.settings.budget} budget.` : `That's ${share}% of your e$${app.settings.budget}.`}`;
        if (document.activeElement !== tryInput) {
            tryInput.value = state.bid.toFixed(2);
        }
        bars?.update({ min: state.minMid, median: state.medMid, bid: state.bid });
        const twinRow = barsTwinRow();
        if (twinRow && bars) {
            twinRow.cells[0].textContent = `Your bid, ${money(state.bid)}`;
            twinRow.cells[1].textContent = String(bars.count(state.bid));
        }
    }

    function barsTwinRow() {
        return proofHost.querySelector(".win-twin tbody tr:nth-child(2)");
    }

    function moveBid(bid, { animate = false, keepFlag = false } = {}) {
        if (!keepFlag) {
            userMoved = Math.abs(bid - suggestion.bid) > 0.005;
            resetButton.hidden = !userMoved;
        }
        if (animate) {
            live.to({ bid });
        } else {
            live.set({ bid });
        }
        announceSoon();
    }

    let announceTimer = null;
    function announceSoon() {
        clearTimeout(announceTimer);
        announceTimer = setTimeout(() => {
            const state = live.current;
            app.announce(`Bid ${money(state.bid)}, about ${chanceText(chanceAt(state.bid))} chance of getting in.`);
        }, 600);
    }

    const final = { ...readings(result, suggestion.bid), bid: Math.min(domain[1], suggestion.bid), mix: 1 };
    const live = createLive({ ...final, bid: 10 }, onFrame);

    function writeUrl() {
        const params = new URLSearchParams({ c: course.code, w: rank });
        if (sectionId) {
            params.set("s", sectionId);
        }
        if (query.has("i")) {
            params.set("i", query.get("i"));
        }
        if (termIndex !== app.settings.termIndex) {
            params.set("t", termIndex);
        }
        if (overrides.seats !== undefined) {
            params.set("n", overrides.seats);
        }
        for (const key of OVERRIDE_KEYS) {
            if (overrides[key] !== undefined && overrides[key] !== "") {
                params.set(key, overrides[key]);
            }
        }
        window.history.replaceState(null, "", `#/result?${params}`);
    }

    function recompute(what, { keepInputs = false } = {}) {
        const before = suggestion.bid;
        const heldBid = live.current.bid;
        compute();
        fromResult = toResult;
        toResult = result;
        fromCurve = toCurve;
        toCurve = chart.bids.map((bid) => winChance(result, bid));
        live.set({ mix: 0 });
        live.to({ ...readings(result, suggestion.bid), mix: 1, bid: userMoved ? heldBid : Math.min(domain[1], suggestion.bid) });
        const delta = suggestion.bid - before;
        changed.textContent = Math.abs(delta) < 0.005
            ? `${what} didn't change the suggested bid.`
            : `${what} moved the suggested bid ${delta >= 0 ? "up" : "down"} ${money(Math.abs(delta))}.`;
        writeUrl();
        renderAllText({ keepInputs });
        buildProof();
    }

    function renderSuggestionNote() {
        const level = riskLevel(riskId);
        answerParts.bidLabel.textContent = `Suggested bid: ${level.name}`;
        const quiet = result.fill < 0.5
            ? " This section may well have seats left over. If it does, any bid wins, so you could try less below."
            : "";
        answerParts.bidNote.textContent = `${level.note}${quiet}`;
    }

    // How close the estimates usually are for this window and kind of section.
    function renderCloseness() {
        const { sealed } = bundle;
        const fillsUp = result.fill >= 0.5;
        const stats = (fillsUp ? sealed.contested_windows : sealed.windows)[result.bucket] ?? sealed.windows[result.bucket];
        if (!stats?.min_typical_miss) {
            closenessLine.textContent = "";
            return;
        }
        closenessLine.textContent = `How close are these? In ${BUCKET_NAMES[result.bucket] ?? result.bucket}${fillsUp ? " sections likely to fill up" : ""}, half our estimates of the min were within ${moneyWhole(stats.min_typical_miss)} of the real one, and half of the median within ${moneyWhole(stats.median_typical_miss)}. The cents on a bid are there so you can type it in, not because we know it that exactly.`;
    }

    // One line of evidence for the chosen level, from the held-back term.
    function renderEvidence() {
        const { sealed } = bundle;
        const fillsUp = result.fill >= 0.5;
        const stats = (fillsUp ? sealed.contested_windows : sealed.windows)[result.bucket];
        const pair = stats?.[riskLevel(riskId).evidence];
        if (!pair) {
            evidenceLine.textContent = "";
            return;
        }
        const term = Object.keys(sealed.terms)[0];
        const where = `${BUCKET_NAMES[result.bucket] ?? result.bucket} sections${fillsUp ? " likely to fill up" : ""}`;
        evidenceLine.textContent = `A rough check from past results: on ${term}, in ${where}, bids at this level won ${Math.round(pair[0] * 100)}% of the time. That's across many sections, so go by your chance above, which is for this section.`;
    }

    function renderChartExplain() {
        const atFloor = winChance(result, 10);
        chartExplain.textContent = `The line shows your chance of getting in at every bid, and yellow marks the likely min to the likely median. Drag the marker, or type a bid.${atFloor >= 0.05
            ? ` The line starts at ${chanceText(atFloor)} because that's the chance this section has seats left over. If it does, any bid wins, whatever the min turns out to be.`
            : ""}`;
    }

    function renderWarning() {
        if (result.fill < 0.5) {
            warningHost.replaceChildren();
            return;
        }
        const nearMin = winChance(result, typical(result, "min"));
        warningHost.replaceChildren(h("p", { class: "warning" },
            h("strong", { text: "This section is likely to fill up." }),
            ` A bid near the min would lose ${lossPhrase(nearMin)}.`
        ));
    }

    function levelBids() {
        return RISK_LEVELS.map((level) => ({ level, bid: suggestBid(result, level.id).bid }));
    }

    function levelMeaning(level, bid, chance) {
        if (level.id === "must") {
            const median = typical(result, "median");
            return bid > median + 0.5
                ? `${moneyWhole(bid - median)} more than the likely median, for about an 80% chance. You pay all of it.`
                : "The likely median already gives about an 80% chance here.";
        }
        return `${level.note} You'd lose ${lossPhrase(chance)}.`;
    }

    function renderTable() {
        tableBody.replaceChildren(...levelBids().map(({ level, bid }) => {
            const chance = winChance(result, bid);
            const radio = h("input", {
                type: "radio",
                name: "risk",
                value: level.id,
                checked: level.id === riskId,
                onchange: () => setRisk(level.id)
            });
            return h("tr", { class: level.id === riskId ? "is-chosen" : null, "data-level": level.id },
                h("th", { scope: "row" },
                    h("label", { class: "risk-option" }, radio, h("span", { text: level.name }))
                ),
                h("td", { class: "num", text: money(bid) }),
                h("td", { class: "num", text: chanceText(chance) }),
                h("td", { text: levelMeaning(level, bid, chance) })
            );
        }));
    }

    function setRisk(id) {
        riskId = id;
        app.saveSettings({ risk: id });
        const before = suggestion.bid;
        suggestion = suggestBid(result, riskId);
        userMoved = false;
        resetButton.hidden = true;
        for (const row of tableBody.rows) {
            row.classList.toggle("is-chosen", row.dataset.level === id);
        }
        const name = riskLevel(id).name;
        const delta = suggestion.bid - before;
        changed.textContent = Math.abs(delta) < 0.005
            ? `${name} gives the same bid here.`
            : `${name} moved your bid ${delta >= 0 ? "up" : "down"} ${money(Math.abs(delta))}.`;
        live.to({ suggested: suggestion.bid, bid: Math.min(domain[1], suggestion.bid) });
        renderSuggestionNote();
        renderEvidence();
        renderTips();
    }

    function siblingRows() {
        return source.sections.slice(0, 60).map((item) => {
            const start = prefill(source, item.section, rank);
            const seats = item.section === sectionId ? values.seats : start.seats ?? values.seats;
            const entry = run(toScenario(course.code, item.instructor, rank, resolve(start, { seats }, rank)));
            return {
                id: item.section,
                instructor: item.instructor ?? "Instructor not listed",
                min: typical(entry, "min"),
                median: typical(entry, "median")
            };
        }).sort((a, b) => a.min - b.min);
    }

    function renderTips() {
        const sibs = source.sections.length > 1 ? siblingRows() : [];
        const current = sibs.find((row) => row.id === sectionId);
        const cheapest = sibs[0];
        const saving = current && cheapest ? current.min - cheapest.min : 0;
        const anchor = (instructor && target.lookups.anchor?.[instructor]) || target.lookups.course_anchor || null;
        const lastFill = (instructor && target.lookups.pair?.[instructor]?.["R1 W1"]?.fill) ?? target.lookups.course?.["R1 W1"]?.fill ?? 0;
        const notes = guidance({
            rank,
            seats: values.seats,
            tier: tierOf(anchor?.[0] ?? null, lastFill),
            filledLast: Boolean(section?.windows?.[R1W1]?.[3]),
            r1Median: values.r1?.median ?? 0,
            adjustedBid: suggestion.adjusted,
            cheaper: current && cheapest.id !== current.id && saving >= 3
                ? { section: cheapest.id, instructor: cheapest.instructor, saving }
                : null,
            median: typical(result, "median")
        });
        const main = notes.filter((note) => !note.foot);
        const foot = notes.find((note) => note.foot);
        // replaceChildren would print a null as text, so absent parts are filtered out.
        tipsHost.replaceChildren(...[
            ...main.map((note) => h("div", { class: "note" },
                h("h3", { class: "note__title", text: note.title }),
                h("p", { text: note.body }),
                note.action ? h("button", {
                    class: "link",
                    type: "button",
                    text: note.action.label,
                    onclick: () => moveBid(note.action.bid, { animate: true })
                }) : null
            )),
            foot ? h("p", { class: "notes__foot", text: `${foot.title}: ${foot.body}` }) : null
        ].filter(Boolean));
    }

    function renderSections() {
        const sibs = source.sections.length > 1 ? siblingRows() : [];
        if (!sibs.length) {
            sectionsHost.replaceChildren();
            return;
        }
        sectionsHost.replaceChildren(
            h("h3", { class: "heading", text: "Other sections of this course" }),
            h("p", { class: "explain explain--wide", text: "Likely prices in this window, cheapest first, using last year's seats for the others. Sections differ mostly by instructor." }),
            h("div", { class: "table-scroll", tabindex: "0", role: "region", "aria-label": "Other sections" },
                h("table", { class: "plain plain--data" },
                    h("thead", {}, h("tr", {},
                        h("th", { scope: "col", text: "Section" }),
                        h("th", { scope: "col", text: "Instructor" }),
                        h("th", { scope: "col", class: "num", text: "Likely min" }),
                        h("th", { scope: "col", class: "num", text: "Likely median" })
                    )),
                    h("tbody", {}, sibs.slice(0, 12).map((row) => h("tr", { class: row.id === sectionId ? "is-suggested" : null },
                        h("th", { scope: "row", text: row.id }),
                        h("td", { text: row.instructor }),
                        h("td", { class: "num", text: moneyWhole(row.min) }),
                        h("td", { class: "num", text: moneyWhole(row.median) })
                    )))
                )
            )
        );
    }

    function renderFlags() {
        termLine.textContent = `For ${meta.targets[termIndex]}`;
        const flags = [];
        const otherTerm = Object.keys(meta.targets).map(Number).find((index) => index !== termIndex);
        if (source.kind === "other-type") {
            flags.push(h("li", {},
                `This course hasn't run in a term like ${meta.targets[termIndex]}, so it may not be offered. `,
                h("button", {
                    class: "link",
                    type: "button",
                    text: `Use ${meta.targets[otherTerm]} instead`,
                    onclick: () => {
                        termIndex = otherTerm;
                        source = sectionSource(detail, termIndex, meta.termNames);
                        target = targetOf(detail, termIndex);
                        recompute(`Changing to ${meta.targets[otherTerm]}`);
                    }
                })
            ));
        }
        if (!hasHistory(detail, termIndex)) {
            flags.push(h("li", { text: "We have no past results for this course in this kind of term, so these numbers are rough." }));
        } else if (!instructor) {
            flags.push(h("li", { text: "No instructor is listed, so this uses the whole course's history." }));
        } else if (!target.lookups.pair?.[instructor]) {
            flags.push(h("li", { text: `We have no past results for ${instructor} in this course, so this leans on the rest of the course.` }));
        }
        const record = values.seats >= 2 && [21, 22, 23].includes(rank) ? leftoverRecord(detail.history, instructor) : null;
        if (record) {
            const price = record.typicalMin === null ? "" : `, with a typical min of e$${record.typicalMin.toFixed(2)} when they did`;
            flags.push(h("li", { text: `${instructor}'s own record in Round 1A: ${record.filled} of ${record.windows} sections with 2 or more seats filled up${price}. Check the suggested bid against this.` }));
        }
        if (rank !== R1W1 && !values.sameTerm) {
            flags.push(h("li", { text: "We don't have this term's results for this section yet, so these ranges are wider. Add them below for a closer estimate." }));
        }
        flagsHost.replaceChildren(...flags);
        flagsHost.hidden = !flags.length;

        const access = windowAccess(app.access(), course, rank);
        const olderWindow = rank === 12 ? "Our data has no Round 1 Window 2 after 2023-24, so this estimate rests on older results. Add this term's Round 1 Window 1 result for a better one." : "";
        const accessNote = access.likely ? "" : `${access.reason}. Check BOSS.`;
        accessLine.textContent = [accessNote, olderWindow].filter(Boolean).join(" ");
        accessLine.hidden = !accessLine.textContent;

        warnHost.replaceChildren(...contradictions(values, base, overrides, rank).map((text) => h("p", { class: "warn", text })));
    }

    function inputField(label, key, lastYear) {
        const id = `in-${key}`;
        return h("div", { class: "num-field" },
            h("label", { for: id, text: label }),
            h("input", {
                id,
                type: "number",
                inputmode: "decimal",
                step: "any",
                min: 0,
                value: overrides[key] ?? "",
                placeholder: lastYear ?? "",
                "aria-describedby": `${id}-was`,
                onchange: (event) => {
                    overrides[key] = event.target.value;
                    recompute("Your number", { keepInputs: true });
                }
            }),
            h("span", { class: "num-field__was", id: `${id}-was`, text: lastYear === null || lastYear === undefined ? "We have no number from last year" : "Last year's number" })
        );
    }

    function renderInputs() {
        const open = inputsHost.querySelector("details")?.open ?? rank !== R1W1;
        const r1 = base.r1;
        const groups = [];
        if (rank !== R1W1) {
            groups.push(
                h("div", { class: "num-group" },
                    h("p", { class: "num-group__title", text: "This section in Round 1 Window 1" }),
                    inputField("Min bid", "r1Min", r1?.min),
                    inputField("Median bid", "r1Median", r1?.median),
                    inputField("Seats open", "r1Seats", r1?.seats),
                    inputField("Seats left after", "r1Left", r1?.left)
                ),
                rank === R1W2 ? null : h("div", { class: "num-group" },
                    h("p", { class: "num-group__title", text: "This section in the last window" }),
                    h("div", { class: "num-field" },
                        h("label", { for: "in-prevFilled", text: "Did it run out of seats?" }),
                        h("select", {
                            id: "in-prevFilled",
                            onchange: (event) => {
                                overrides.prevFilled = event.target.value;
                                recompute("Your answer", { keepInputs: true });
                            }
                        },
                            h("option", { value: "", selected: !overrides.prevFilled, text: base.previous ? `Last year: ${base.previous.filled ? "yes" : "no"}` : "Not known" }),
                            h("option", { value: "yes", selected: overrides.prevFilled === "yes", text: "Yes" }),
                            h("option", { value: "no", selected: overrides.prevFilled === "no", text: "No" })
                        )
                    ),
                    inputField("Min bid", "prevMin", base.previous?.min),
                    inputField("Median bid", "prevMedian", base.previous?.median)
                )
            );
        }
        groups.push(h("div", { class: "num-group" },
            h("p", { class: "num-group__title", text: "Seats right now" }),
            inputField("Seats open across the course", "courseOpen", base.otherSeats + Math.max(values.seats, 1)),
            inputField("Seats open in this instructor's other sections", "profOtherOpen", base.profOtherOpen)
        ));
        inputsHost.replaceChildren(h("details", { class: "fold fold--numbers", open },
            h("summary", { text: "Add this section's results from this term" }),
            h("p", { class: "fold__hint", text: rank === R1W1
                ? "BOSS has no results yet for this term's first window, so only the seats can change this estimate."
                : "BOSS publishes results after each window. Your own section's min and median are enough." }),
            groups.filter(Boolean)
        ));
    }

    function renderAllText({ keepInputs = false } = {}) {
        renderSuggestionNote();
        renderChartExplain();
        renderWarning();
        renderTable();
        renderEvidence();
        renderCloseness();
        renderTips();
        renderFlags();
        renderSections();
        // Typing in a number field leaves that field in place, so focus isn't lost.
        if (!keepInputs) {
            renderInputs();
        }
    }

    // Proof ---------------------------------------------------------------

    function pastRows() {
        const rows = detail.history.filter((row) => row[1] === rank);
        const hasPrice = (row) => row[6] !== null || row[7] !== null;
        const own = instructor ? rows.filter((row) => row[3] === instructor) : [];
        const useOwn = own.some(hasPrice);
        const pool = useOwn ? own : rows;
        const terms = [...new Set(pool.map((row) => row[0]))].sort((a, b) => a - b);
        return {
            own: useOwn,
            terms: terms.slice(-10).map((tidx) => {
                const inTerm = pool.filter((row) => row[0] === tidx);
                const mins = inTerm.map((row) => row[6]).filter((value) => value !== null);
                const medians = inTerm.map((row) => row[7]).filter((value) => value !== null);
                const seats = inTerm.reduce((sum, row) => sum + Math.max(row[4], 0), 0);
                const left = inTerm.reduce((sum, row) => sum + Math.max(row[5], 0), 0);
                return {
                    term: meta.termNames[tidx],
                    min: mins.length ? middle(mins) : null,
                    median: medians.length ? middle(medians) : null,
                    sections: inTerm.length,
                    seats,
                    outcome: !mins.length ? "No bids" : left > 0 ? "Seats left over" : "Ran out of seats"
                };
            })
        };
    }

    function saidRows() {
        const instructors = new Map(detail.history.map((row) => [`${row[0]}|${row[1]}|${row[2]}`, row[3]]));
        const inWindow = (detail.said ?? []).filter((row) => row[1] === rank && row[5] !== null);
        const own = instructor ? inWindow.filter((row) => instructors.get(`${row[0]}|${row[1]}|${row[2]}`) === instructor) : [];
        const chosen = own.length ? own : inWindow;
        return {
            own: own.length > 0,
            rows: chosen.slice(-8).map(([tidx, , sectionName, lo, hi, actual]) => ({
                term: meta.termNames[tidx],
                label: `${shortTerm(meta.termNames[tidx])} ${sectionName}`,
                section: sectionName,
                lo,
                hi,
                actual,
                inside: actual >= lo && actual <= hi
            }))
        };
    }

    function ensureCases() {
        const band = Math.min(100, Math.max(10, Math.floor(typical(result, "median") / 10) * 10));
        const key = `${result.bucket}|${band}`;
        if (key === casesKey) {
            return;
        }
        casesKey = key;
        cases = null;
        loadComparables(result.bucket).then((file) => {
            if (casesKey !== key) {
                return;
            }
            cases = (file.bands[String(band)] ?? []).map(([term, price, filled]) => ({
                term: meta.termNames[term],
                price,
                filled: Boolean(filled)
            }));
            buildProof();
        }).catch(() => {
            cases = [];
            buildProof();
        });
    }

    function proofBlock(title, explain, body, twin) {
        return h("article", { class: "proof-block" },
            h("h3", { class: "heading", text: title }),
            h("p", { class: "explain explain--wide", text: explain }),
            body,
            twin
        );
    }

    function emptyPlot(text) {
        return h("p", { class: "plot-empty", text });
    }

    function buildProof() {
        ensureCases();
        stopProof.forEach((stop) => stop());
        stopProof = [];
        const w = windowOf(rank);
        const openTwins = [...proofHost.querySelectorAll("details")].map((item) => item.open);

        const past = pastRows();
        const priced = past.terms.filter((row) => row.min !== null);
        const pastHost = h("div", { class: "chart-host" });
        const pastSeats = priced.length ? middle(priced.map((row) => row.seats)) : null;
        const seatsNote = pastSeats === null || Math.abs(pastSeats - values.seats) <= Math.max(1, pastSeats * 0.25)
            ? ""
            : ` Those terms usually had about ${pastSeats} ${pastSeats === 1 ? "seat" : "seats"} open and you have ${values.seats}, which is why our estimate is ${values.seats > pastSeats ? "lower" : "higher"} than these prices. More seats usually mean lower prices.`;
        const pastBlock = proofBlock(
            past.own ? "What this section went for before" : "What this course went for before",
            priced.length
                ? `Each dot is a past term in ${w.name}. The lower line is the min bid and the upper line is the median bid.${seatsNote}`
                : `Nobody has bid in ${w.name} before, so there's nothing to chart.`,
            priced.length ? pastHost : emptyPlot("No past prices for this window."),
            priced.length ? tableTwin("Show as a table", ["Term", "Min bid", "Median bid", "Seats", "How it ended"], past.terms.map((row) => [
                row.term,
                row.min === null ? "None" : moneyWhole(row.min),
                row.median === null ? "None" : moneyWhole(row.median),
                row.seats,
                row.outcome
            ]), "Past results as a table") : null
        );

        const barsHost = h("div", { class: "chart-host" });
        const barsTwin = h("div", { class: "win-twin" });
        const winBlock = proofBlock(
            "How often would this bid have won?",
            cases === null
                ? "Counting similar past sections."
                : `Out of ${(cases.length).toLocaleString("en-SG")} past sections in this window with a similar price. This is a rough check from other sections, so go by your chance above, which is for this section.`,
            cases?.length ? barsHost : emptyPlot(cases === null ? "Loading." : "No similar past sections in this window."),
            barsTwin
        );

        const said = saidRows();
        const saidHost = h("div", { class: "chart-host" });
        const inside = said.rows.filter((row) => row.inside).length;
        const saidBlock = proofBlock(
            "How close were past predictions?",
            said.rows.length
                ? `The blue bar is the likely range we would have given for the min bid, and the diamond is what really happened. Here ${inside} of ${said.rows.length} landed inside. Across all sections it's about ${Math.round(bundle.benchmarks.subsets["All sections"].min_cover_80 * 10)} in 10.`
                : "We have no past predictions to check for this window.",
            said.rows.length ? saidHost : null,
            said.rows.length ? tableTwin("Show as a table", ["Term", "Section", "Likely range", "Actual min bid", "Inside the range?"], said.rows.map((row) => [
                row.term, row.section, `${moneyWhole(row.lo)} to ${moneyWhole(row.hi)}`, moneyWhole(row.actual), row.inside ? "Yes" : "No"
            ]), "Past predictions as a table") : null
        );

        proofHost.replaceChildren(pastBlock, winBlock, saidBlock);
        proofHost.querySelectorAll("details").forEach((item, index) => {
            item.open = Boolean(openTwins[index]);
        });

        if (priced.length) {
            stopProof.push(Charts.trendChart(pastHost, {
                labels: past.terms.map((row) => shortTerm(row.term)),
                series: [
                    { name: "Median", kind: "median", values: past.terms.map((row) => row.median) },
                    { name: "Min", kind: "min", values: past.terms.map((row) => row.min) }
                ],
                label: "Past min and median bids by term. A table is available below."
            }));
        }
        if (said.rows.length) {
            stopProof.push(Charts.rangeRows(saidHost, said.rows, "Predicted range against the actual min bid. A table is available below."));
        }
        bars = null;
        if (cases?.length) {
            bars = Charts.winBars(barsHost, cases, [
                { key: "min", name: "A bid at the likely min" },
                { key: "bid", name: "Your bid", strong: true },
                { key: "median", name: "A bid at the likely median" }
            ]);
            const state = live.current;
            bars.update({ min: state.minMid, median: state.medMid, bid: state.bid });
            barsTwin.replaceChildren(tableTwin("Show as a table", ["Bid", "Would have won", "Out of"], [
                [`Likely min, ${moneyWhole(state.minMid)}`, bars.count(state.minMid), cases.length],
                [`Your bid, ${money(state.bid)}`, bars.count(state.bid), cases.length],
                [`Likely median, ${moneyWhole(state.medMid)}`, bars.count(state.medMid), cases.length]
            ], "Past wins as a table"));
        }
    }

    const termLine = h("p", { class: "sub sub--term" });

    const windowSelect = h("select", {
        id: "result-window",
        onchange: () => {
            const previous = windowOf(rank).name;
            rank = Number(windowSelect.value);
            recompute(`Changing from ${previous} to ${windowOf(rank).name}`);
        }
    }, WINDOWS.map((w) => {
        return h("option", { value: w.rank, selected: w.rank === rank, text: w.name });
    }));

    const seatControl = stepper(values.seats, (value) => {
        const previous = values.seats;
        overrides.seats = value;
        recompute(`Going from ${previous} to ${value} ${value === 1 ? "seat" : "seats"}`);
    }, "Seats open now");

    const page = h("div", { class: "page page--result" },
        h("section", { class: "result-head" },
            h("div", {},
                h("p", { class: "crumb" }, h("a", { href: `#/choose?c=${encodeURIComponent(course.code)}`, text: "Change section" })),
                h("h1", { class: "title" }, h("a", { class: "title-link", href: `#/course/${encodeURIComponent(course.code)}`, text: course.title })),
                h("p", { class: "sub", text: `${course.code}${section ? `, section ${section.section}` : ""}${instructor ? ` with ${instructor}` : ""}` }),
                termLine
            ),
            h("div", { class: "inputs" },
                h("div", {},
                    h("label", { class: "field-label", for: "result-window", text: "Window" }),
                    windowSelect
                ),
                h("div", {},
                    h("p", { class: "field-label", text: "Seats open now" }),
                    seatControl.element
                )
            )
        ),
        h("section", { "aria-label": "Your answer" },
            h("dl", { class: "answers" },
                h("div", { class: "answer" },
                    h("dt", { text: "Possible min bid" }),
                    answerParts.minValue,
                    answerParts.minNote
                ),
                h("div", { class: "answer" },
                    h("dt", { text: "Possible median bid" }),
                    answerParts.medValue,
                    answerParts.medNote
                ),
                h("div", { class: "answer answer--bid" },
                    answerParts.bidLabel,
                    h("dd", { class: "answer__value" }, answerParts.bidValue),
                    answerParts.bidNote
                ),
                h("div", { class: "answer" },
                    h("dt", { text: "Your chance of getting in" }),
                    answerParts.chanceValue,
                    answerParts.chanceNote
                )
            ),
            changed,
            h("p", { class: "definition", text: "The min bid is the lowest bid that won a seat, and the median is the middle one. BOSS publishes both after each window. These are our estimates for this window. \u201cLikely\u201d means the real number should land in that range about 8 times in 10." }),
            closenessLine,
            warningHost,
            accessLine,
            warnHost,
            flagsHost
        ),
        h("section", { class: "section" },
            h("h2", { class: "heading heading--large", text: "How much risk do you want to take?" }),
            h("p", { class: "explain explain--wide", text: "Choose one and your suggested bid changes. We'll remember it." }),
            h("div", { class: "table-scroll space-table", tabindex: "0", role: "region", "aria-label": "Compare risk levels" },
                h("table", { class: "bid-table risk-table" },
                    h("thead", {}, h("tr", {},
                        h("th", { scope: "col", text: "Your approach" }),
                        h("th", { scope: "col", class: "num", text: "Bid" }),
                        h("th", { scope: "col", class: "num", text: "Chance of getting in" }),
                        h("th", { scope: "col", text: "What it means" })
                    )),
                    tableBody
                )
            ),
            evidenceLine
        ),
        h("section", { class: "section" },
            h("h2", { class: "heading heading--large", text: "Try a different bid" }),
            chartExplain,
            chartHost,
            h("div", { class: "try-row" },
                readout,
                h("div", { class: "try" },
                    h("label", { for: "try-bid", text: "Try a bid" }),
                    h("span", { class: "try__prefix", text: "e$" }),
                    tryInput,
                    resetButton
                )
            ),
            h("p", { class: "definition", text: "If you win, you pay your full bid. If you lose, your e$ come back, but you don't get the seat, so you'd need a later window." }),
            inputsHost
        ),
        h("section", { class: "section" },
            h("h2", { class: "heading heading--large", text: "Why these numbers" }),
            proofHost
        ),
        h("section", { class: "section" },
            h("h2", { class: "heading heading--large", text: "What we can't see" }),
            h("ul", { class: "limits__list" },
                h("li", { text: "What other students are bidding right now. Bids only appear after a window ends." }),
                h("li", { text: "Class times. They aren't in the data, so compare sections yourself." }),
                h("li", { text: "Exact prices. Two identical sections can go for different prices, so these are ranges." })
            ),
            h("p", { class: "limits__accuracy" }, h("a", { href: "#/accuracy", text: "See how accurate this has been" }))
        ),
        h("details", { class: "more section" },
            h("summary", { text: "More detail" }),
            h("div", { class: "more__body" }, tipsHost, sectionsHost)
        )
    );

    host.append(page);
    renderAllText();
    buildProof();
    onFrame(live.current);
    // The one reveal on arrival: the marker travels up from the e$10 floor.
    requestAnimationFrame(() => live.to(final, "draw"));

    return () => {
        live.stop();
        clearTimeout(announceTimer);
        chart.destroy();
        stopProof.forEach((stop) => stop());
    };
}
