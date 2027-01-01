// Course profile, and the plain list that leads to it.
// Only what the exports hold: no timings, credit units or prerequisites. The
// export's Description column is the course title, so that is the description.

import * as Charts from "../charts.js";
import { loadCourse } from "../data.js";
import { h, moneyWhole, percent, tableTwin } from "../dom.js";
import { ROUND_GROUPS, WINDOWS, firstLikelyRound, roundAccess, schoolName } from "../rules.js";
import { R1W1, sectionSource } from "../scenario.js";

const MAX_LIST = 40;

function middle(values) {
    const sorted = [...values].sort((a, b) => a - b);
    return sorted[Math.floor((sorted.length - 1) / 2)];
}

export async function loadCourseRoute(app, route) {
    const course = app.bundle.courses.find((item) => item.code === route.arg);
    if (!course) {
        throw new Error(`There is no course ${route.arg ?? ""} in the data.`);
    }
    return { course, detail: await loadCourse(course.code) };
}

export function coursesScreen(host, app) {
    const { courses } = app.bundle;
    const input = h("input", {
        class: "search",
        type: "search",
        id: "course-filter",
        autocomplete: "off",
        placeholder: "Filter by code or title",
        oninput: () => paint(input.value)
    });
    const list = h("ul", { class: "results" });
    const count = h("p", { class: "count", role: "status" });

    function paint(query) {
        const needle = query.toLowerCase();
        const found = courses.filter((c) => `${c.code} ${c.title}`.toLowerCase().includes(needle));
        const shown = found.slice(0, MAX_LIST);
        count.textContent = found.length > shown.length
            ? `${found.length} courses, showing the first ${shown.length}. Type to narrow it.`
            : found.length
                ? `${found.length} ${found.length === 1 ? "course" : "courses"}`
                : "No courses match. Try part of a code or title.";
        list.replaceChildren(...shown.map((c) => {
            const first = firstLikelyRound(app.access(), c);
            return h("li", {},
                h("a", { class: "result", href: `#/course/${encodeURIComponent(c.code)}` },
                    h("span", { class: "result__code", text: c.code }),
                    h("span", { class: "result__title", text: c.title }),
                    h("span", { class: "result__open", text: first ? `Likely open from ${first.name}` : "Check BOSS for access" })
                )
            );
        }));
    }

    paint("");

    host.append(h("div", { class: "page" },
        h("section", { class: "ledger" },
            h("div", { class: "stub" },
                h("h1", { class: "title", text: "Courses" }),
                h("p", { class: "lede", text: "Past prices and instructors for every course we have data on." })
            ),
            h("div", { class: "plotcol" },
                h("label", { class: "field-label", for: "course-filter", text: "Find a course" }),
                input,
                count,
                list
            )
        )
    ));
}

function windowRows(detail, meta) {
    return WINDOWS.map((window) => {
        const rows = detail.history.filter((row) => row[1] === window.rank);
        const terms = [...new Set(rows.map((row) => row[0]))].sort((a, b) => a - b).map((tidx) => {
            const inTerm = rows.filter((row) => row[0] === tidx);
            const mins = inTerm.map((row) => row[6]).filter((value) => value !== null);
            const medians = inTerm.map((row) => row[7]).filter((value) => value !== null);
            return {
                term: meta.termNames[tidx],
                min: mins.length ? middle(mins) : null,
                median: medians.length ? middle(medians) : null,
                seats: inTerm.reduce((sum, row) => sum + Math.max(row[4], 0), 0),
                left: inTerm.reduce((sum, row) => sum + Math.max(row[5], 0), 0)
            };
        });
        const latest = [...terms].reverse().find((term) => term.min !== null) ?? null;
        return {
            name: window.name,
            short: window.name.replace("Round ", "").replace(" Window ", " W"),
            latest,
            taken: latest && latest.seats > 0 ? Math.max(0, 1 - latest.left / latest.seats) : null
        };
    });
}

export function courseScreen(host, app, route, loaded) {
    const { meta } = app.bundle;
    const { course, detail } = loaded;
    const rows = windowRows(detail, meta);
    const source = sectionSource(detail, app.settings.termIndex, meta.termNames);
    const hasPrices = rows.some((row) => row.latest);

    const chartHost = h("div", { class: "chart-host" });
    const plot = h("div", { class: "plotcol" },
        hasPrices ? chartHost : h("p", { class: "plot-empty", text: "No window of this course has had any bids." }),
        hasPrices ? tableTwin(
            "Show as a table",
            ["Window", "Term", "Min bid", "Median bid", "Seats taken"],
            rows.map((row) => [
                row.name,
                row.latest ? row.latest.term : "None",
                row.latest ? moneyWhole(row.latest.min) : "No bids",
                row.latest ? moneyWhole(row.latest.median) : "No bids",
                row.taken === null ? "None" : percent(row.taken)
            ])
        ) : null
    );

    const disconnect = hasPrices ? Charts.trendChart(chartHost, {
        labels: rows.map((row) => row.short),
        series: [
            { name: "Median", kind: "median", values: rows.map((row) => row.latest?.median ?? null) },
            { name: "Min", kind: "min", values: rows.map((row) => row.latest?.min ?? null) }
        ],
        label: `Min and median bids through the term for ${course.code}. A table is available below.`
    }) : () => {};

    const sectionRows = source.sections.map((section) => {
        const r1 = section.windows?.[R1W1];
        const priced = r1 && r1[1] !== null;
        return h("tr", {},
            h("th", { scope: "row", text: section.section }),
            h("td", { text: section.instructor ?? "Not listed" }),
            h("td", { class: "num", text: String(section.capacity ?? "None") }),
            h("td", { class: "num", text: priced ? moneyWhole(r1[1]) : "None" }),
            h("td", { class: "num", text: priced ? moneyWhole(r1[2]) : "None" }),
            h("td", {}, h("a", {
                href: `#/choose?c=${encodeURIComponent(course.code)}&s=${encodeURIComponent(section.section)}`,
                "aria-label": `Bid on section ${section.section}`,
                text: "Bid"
            }))
        );
    });

    const access = ROUND_GROUPS.map((group) => {
        const result = roundAccess(app.access(), course, group.id);
        return h("li", { class: result.likely ? "" : "closed" },
            h("strong", { text: group.name }),
            h("span", { text: result.likely ? "Likely open to you" : result.reason })
        );
    });

    const offered = [course.t1 ? "Term 1" : null, course.t2 ? "Term 2" : null].filter(Boolean).join(" and ");
    const capacities = source.sections.map((section) => section.capacity).filter(Boolean);
    const classSize = capacities.length ? middle(capacities) : null;

    host.append(h("div", { class: "page" },
        h("section", { class: "ledger" },
            h("div", { class: "stub" },
                h("p", { class: "crumb" }, h("a", { href: "#/courses", text: "All courses" })),
                h("h1", { class: "title", text: course.title }),
                h("p", { class: "sub", text: course.code }),
                h("dl", { class: "facts facts--stack" },
                    h("div", {}, h("dt", { text: "School" }), h("dd", { text: `${schoolName(course.school)} (${course.school})` })),
                    h("div", {}, h("dt", { text: "Offered in" }), h("dd", { text: offered || "Not known" })),
                    h("div", {}, h("dt", { text: "Typical class size" }), h("dd", { text: classSize ? String(classSize) : "Not known" })),
                    course.core ? h("div", {}, h("dt", { text: "Type" }), h("dd", { text: "Core Module" })) : null
                )
            ),
            h("div", { class: "plotcol" },
                h("h2", { class: "heading", text: source.term ? `Sections in ${source.term}` : "Sections" }),
                h("p", { class: "explain explain--wide", text: "Min and median bids are from Round 1." }),
                source.sections.length ? h("div", { class: "table-scroll", tabindex: "0", role: "region", "aria-label": "Sections" },
                    h("table", { class: "plain plain--data" },
                        h("thead", {}, h("tr", {},
                            h("th", { scope: "col", text: "Section" }),
                            h("th", { scope: "col", text: "Instructor" }),
                            h("th", { scope: "col", class: "num", text: "Size" }),
                            h("th", { scope: "col", class: "num", text: "Min bid" }),
                            h("th", { scope: "col", class: "num", text: "Median bid" }),
                            h("th", { scope: "col", text: "Bid" })
                        )),
                        h("tbody", {}, sectionRows)
                    )
                ) : h("p", { class: "plot-empty", text: "We have no past sections for this course." })
            )
        ),
        h("section", { class: "ledger section" },
            h("div", { class: "stub" },
                h("h2", { class: "heading", text: "Prices through the term" }),
                h("p", { class: "explain", text: "Each dot is the most recent result for that window. The lower line is the min bid and the upper line is the median bid." })
            ),
            plot
        ),
        h("section", { class: "ledger section" },
            h("div", { class: "stub" },
                h("h2", { class: "heading", text: "Can you bid for this?" }),
                h("p", { class: "explain", text: "A guide based on your school. Check BOSS for what you can really bid." })
            ),
            h("div", { class: "plotcol" }, h("ul", { class: "access" }, access))
        )
    ));

    return disconnect;
}
