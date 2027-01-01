// Choose: four steps that genuinely run in order. Windows that look closed say
// why but stay selectable, because eligibility here is advice, not a rule.

import { loadCourse } from "../data.js";
import { h, moneyWhole } from "../dom.js";
import { ROUND_GROUPS, WINDOWS, firstLikelyRound, roundAccess } from "../rules.js";
import { R1W1, prefill, sectionSource } from "../scenario.js";

const MAX_RESULTS = 30;

function matches(course, query) {
    const text = `${course.code} ${course.title}`.toLowerCase();
    return query.toLowerCase().split(/\s+/).every((word) => text.includes(word));
}

export function stepper(value, onChange, label, min = 0) {
    const input = h("input", {
        class: "stepper__input",
        type: "number",
        inputmode: "numeric",
        min,
        max: 999,
        value,
        "aria-label": label,
        onchange: () => {
            const next = Math.max(min, Math.round(Number(input.value) || 0));
            input.value = next;
            onChange(next);
        }
    });
    const step = (delta) => {
        const next = Math.max(min, (Number(input.value) || 0) + delta);
        input.value = next;
        onChange(next);
    };
    return {
        element: h("div", { class: "stepper" },
            h("button", { type: "button", "aria-label": `One fewer: ${label}`, text: "−", onclick: () => step(-1) }),
            input,
            h("button", { type: "button", "aria-label": `One more: ${label}`, text: "+", onclick: () => step(1) })
        ),
        set(next) {
            input.value = next;
        }
    };
}

export function chooseScreen(host, app, route) {
    const { courses, meta } = app.bundle;
    const termIndex = app.settings.termIndex;
    const selection = { course: null, detail: null, source: null, sectionId: null, instructor: null, rank: null, seats: null, seatsTouched: false };

    const stepCourse = h("div");
    const stepSection = h("div");
    const stepWindow = h("div");
    const stepSeats = h("div");

    function row(number, title, hint, body) {
        return h("section", { class: "step", "aria-label": `Step ${number}: ${title}` },
            h("div", { class: "stub" },
                h("p", { class: "step__number", text: String(number) }),
                h("h2", { class: "heading", text: title }),
                hint ? h("p", { class: "step__hint", text: hint }) : null
            ),
            h("div", { class: "plotcol" }, body)
        );
    }

    async function pick(course) {
        selection.course = course;
        selection.sectionId = null;
        selection.instructor = null;
        selection.detail = null;
        renderCourse();
        stepSection.replaceChildren(h("p", { class: "waiting", role: "status", text: "Loading sections." }));
        try {
            selection.detail = await loadCourse(course.code);
        } catch (error) {
            stepSection.replaceChildren(h("p", { class: "warn", role: "alert", text: error.message }));
            return;
        }
        selection.source = sectionSource(selection.detail, termIndex, meta.termNames);
        if (selection.source.sections.length === 1) {
            selection.sectionId = selection.source.sections[0].section;
            selection.instructor = selection.source.sections[0].instructor;
        }
        const presetSection = route.query.get("s");
        if (presetSection && selection.source.sections.some((item) => item.section === presetSection)) {
            selection.sectionId = presetSection;
            selection.instructor = selection.source.sections.find((item) => item.section === presetSection).instructor;
        }
        renderAll();
        (stepSection.querySelector("input") || stepWindow.querySelector("input"))?.focus();
    }

    function renderCourse() {
        if (selection.course) {
            const c = selection.course;
            stepCourse.replaceChildren(h("div", { class: "picked" },
                h("div", {},
                    h("p", { class: "picked__main", text: `${c.code} ${c.title}` }),
                    h("p", { class: "picked__sub", text: `${c.school}, ${c.sections} ${c.sections === 1 ? "section" : "sections"} in the data` })
                ),
                h("button", {
                    class: "link",
                    type: "button",
                    text: "Change course",
                    onclick: () => {
                        selection.course = null;
                        selection.detail = null;
                        selection.source = null;
                        selection.sectionId = null;
                        selection.instructor = null;
                        renderAll();
                        stepCourse.querySelector("input")?.focus();
                    }
                })
            ));
            return;
        }

        const count = h("p", { class: "count", role: "status" });
        const list = h("ul", { class: "results" });
        const input = h("input", {
            class: "search",
            type: "search",
            id: "course-search",
            autocomplete: "off",
            placeholder: "Try FNCE101 or valuation",
            oninput: () => paint(input.value)
        });

        function paint(query) {
            const found = courses.filter((c) => matches(c, query));
            const shown = found.slice(0, MAX_RESULTS);
            count.textContent = found.length > shown.length
                ? `${found.length} courses, showing the first ${shown.length}. Type more to narrow it.`
                : found.length
                    ? `${found.length} ${found.length === 1 ? "course" : "courses"}`
                    : "No courses match. Try part of a code or title.";
            list.replaceChildren(...shown.map((c) => {
                const first = firstLikelyRound(app.access(), c);
                return h("li", {},
                    h("button", { type: "button", class: "result", onclick: () => pick(c) },
                        h("span", { class: "result__code", text: c.code }),
                        h("span", { class: "result__title", text: c.title }),
                        h("span", { class: "result__open", text: first ? `Likely open from ${first.name}` : "Check BOSS for access" })
                    )
                );
            }));
        }

        stepCourse.replaceChildren(
            h("label", { class: "field-label", for: "course-search", text: "Course code or title" }),
            input,
            count,
            list
        );
        paint("");
    }

    function sectionLine(item) {
        const r1 = item.windows?.[R1W1];
        if (!r1) {
            return "No Round 1 result last time";
        }
        if (r1[1] === null) {
            return "No bids in Round 1 last time";
        }
        return `Last time in Round 1: min ${moneyWhole(r1[1])}, median ${moneyWhole(r1[2])}${r1[3] ? ", ran out of seats" : ""}`;
    }

    function renderSection() {
        if (!selection.course) {
            stepSection.replaceChildren(h("p", { class: "waiting", text: "Choose a course first." }));
            return;
        }
        if (!selection.source) {
            return;
        }
        const { source, detail } = selection;
        const parts = [];

        if (source.kind === "same-type") {
            parts.push(h("p", { class: "source-note", text: `Sections from ${source.term}, the latest term of this type. This term's list isn't in the data, so check it against BOSS.` }));
        } else if (source.kind === "other-type") {
            parts.push(h("p", { class: "source-note", text: `This course hasn't run in a term like ${meta.targets[termIndex]} in the data. These sections are from ${source.term}, so it may not be offered this term.` }));
        } else {
            parts.push(h("p", { class: "source-note", text: "No past sections for this course. You can still continue, and the result will say how little it has to go on." }));
        }

        if (source.sections.length) {
            parts.push(h("fieldset", { class: "choices" },
                h("legend", { class: "sr-only", text: "Section and instructor" }),
                source.sections.map((item) => h("label", { class: "choice" },
                    h("input", {
                        type: "radio",
                        name: "section",
                        checked: selection.sectionId === item.section,
                        onchange: () => {
                            selection.sectionId = item.section;
                            selection.instructor = item.instructor;
                            selection.seatsTouched = false;
                            renderInstructor();
                            renderSeats();
                        }
                    }),
                    h("span", { class: "choice__main", text: `${item.section}  ${item.instructor ?? "Instructor not listed"}` }),
                    h("span", { class: "choice__sub", text: sectionLine(item) })
                ))
            ));
        }

        const instructors = [...new Set((detail.instructors ?? []).map((name) => name.trim()))];
        if (instructors.length) {
            const holder = h("div", { class: "other-prof" });
            parts.push(holder);
            renderInstructor = () => {
                const current = instructors.includes(selection.instructor) ? selection.instructor : "";
                holder.replaceChildren(
                    h("label", { class: "field-label", for: "other-prof", text: "Someone else teaching it this term?" }),
                    h("select", {
                        id: "other-prof",
                        onchange: (event) => {
                            selection.instructor = event.target.value || null;
                            renderSeats();
                        }
                    },
                        h("option", { value: "", selected: !current, text: "Instructor not listed" }),
                        instructors.map((name) => h("option", { value: name, selected: name === current, text: name }))
                    )
                );
            };
            renderInstructor();
        } else {
            renderInstructor = () => {};
        }
        stepSection.replaceChildren(...parts);
    }

    let renderInstructor = () => {};

    function renderWindow() {
        if (!selection.course) {
            stepWindow.replaceChildren(h("p", { class: "waiting", text: "Choose a course first." }));
            return;
        }
        const groups = ROUND_GROUPS.map((group) => {
            const access = roundAccess(app.access(), selection.course, group.id);
            const windows = WINDOWS.filter((w) => w.group === group.id);
            return h("div", { class: access.likely ? "term-group" : "term-group term-group--unsure" },
                h("p", { class: "term-group__name", text: group.name }),
                h("div", { class: "term-group__windows" }, windows.map((w) => h("label", { class: "term-window" },
                    h("input", {
                        type: "radio",
                        name: "window",
                        checked: selection.rank === w.rank,
                        "aria-label": `${w.short}, ${w.name}${access.likely ? "" : `. ${access.reason}`}`,
                        onchange: () => {
                            selection.rank = w.rank;
                            selection.seatsTouched = false;
                            renderSeats();
                        }
                    }),
                    h("span", { text: w.short })
                ))),
                access.likely ? null : h("p", { class: "term-group__reason", text: access.reason })
            );
        });
        stepWindow.replaceChildren(h("fieldset", { class: "term" },
            h("legend", { class: "sr-only", text: "Bidding window" }),
            groups
        ));
    }

    function renderSeats() {
        if (!selection.source || !selection.rank) {
            stepSeats.replaceChildren(h("p", { class: "waiting", text: "Choose a section and a window first." }));
            return;
        }
        const base = prefill(selection.source, selection.sectionId, selection.rank);
        if (!selection.seatsTouched) {
            selection.seats = base.seats;
        }
        const warn = h("p", { class: "warn", role: "alert" });
        const seats = stepper(selection.seats ?? "", (value) => {
            selection.seats = value;
            selection.seatsTouched = true;
            stepSeats.querySelector("input")?.removeAttribute("aria-invalid");
            warn.textContent = base.capacity && value > base.capacity
                ? `That's more than this section's class size of ${base.capacity}. Check the number in BOSS.`
                : "";
            hint.textContent = hintText();
        }, "Seats open now");

        function hintText() {
            if (selection.seatsTouched) {
                return "Your number. Everything else starts from last year, and you can add this term's results on the next screen.";
            }
            if (base.seats !== null) {
                return `Last year's number, from ${base.term}. Replace it with what BOSS shows for this section now.`;
            }
            return `${base.term ? `${base.term} has no figure for this window.` : "No past figure."} Enter what BOSS shows for this section now.`;
        }

        const hint = h("p", { class: "step__hint", text: hintText() });

        stepSeats.replaceChildren(
            h("p", { class: "field-label", text: "Seats open now" }),
            seats.element,
            warn,
            hint,
            h("button", {
                class: "button",
                type: "button",
                text: "Show my bid",
                onclick: () => {
                    if (selection.seats === null || selection.seats === "") {
                        warn.textContent = "Enter the seats open now. The answer depends on it.";
                        const field = stepSeats.querySelector("input");
                        field?.setAttribute("aria-invalid", "true");
                        field?.focus();
                        return;
                    }
                    const params = new URLSearchParams({ c: selection.course.code, w: selection.rank, n: selection.seats });
                    if (selection.sectionId) {
                        params.set("s", selection.sectionId);
                    }
                    const section = selection.source.sections.find((item) => item.section === selection.sectionId);
                    if (selection.instructor !== (section?.instructor ?? null)) {
                        params.set("i", selection.instructor ?? "");
                    }
                    app.go(`#/result?${params}`);
                }
            })
        );
    }

    function renderAll() {
        renderCourse();
        renderSection();
        renderWindow();
        renderSeats();
    }

    renderAll();

    host.append(h("div", { class: "page" },
        h("h1", { class: "title page-title", text: "Choose a section" }),
        row(1, "Course", null, stepCourse),
        row(2, "Section and instructor", "Price depends far more on the instructor than on the section number.", stepSection),
        row(3, "Window", "Some rounds may not be open to you. They say so, and you still get numbers.", stepWindow),
        row(4, "Seats", null, stepSeats)
    ));

    const preset = route.query.get("c");
    if (preset) {
        const course = courses.find((c) => c.code === preset);
        if (course) {
            pick(course);
        }
    }
}
