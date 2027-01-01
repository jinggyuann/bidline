// Settings as one sentence. Major and second major are free text: the exports have
// no major-to-module list, so they're for the student's own reference and never
// change what can be predicted. The table beside them shows likely access only.

import { h } from "../dom.js";
import { RISK_LEVELS, SCHOOLS, riskLevel, roundSummary } from "../rules.js";

function select(label, value, options, onChange) {
    return h("select", {
        class: "inline",
        "aria-label": label,
        onchange: (event) => onChange(event.target.value)
    }, options.map(([optionValue, text]) => h("option", {
        value: optionValue,
        selected: String(optionValue) === String(value),
        text
    })));
}

function textField(label, value, placeholder, onChange) {
    return h("input", {
        class: "inline inline--text",
        type: "text",
        value,
        placeholder,
        "aria-label": label,
        onchange: (event) => onChange(event.target.value.trim())
    });
}

export function setupScreen(host, app) {
    const { meta } = app.bundle;
    const settings = app.settings;
    const summaryBody = h("tbody");

    function renderSummary() {
        summaryBody.replaceChildren(...roundSummary(app.access()).map((row) => h("tr", {},
            h("th", { scope: "row", text: row.round }),
            h("td", { text: row.what })
        )));
    }

    function update(change) {
        app.saveSettings(change);
        renderSummary();
    }

    const sentence = h("p", { class: "sentence" },
        "I'm a ",
        select("Year of study", settings.year, [1, 2, 3, 4].map((y) => [y, `Year ${y}`]), (v) => update({ year: Number(v) })),
        " student in ",
        select("School", settings.school, SCHOOLS.map((s) => [s.id, s.id]), (v) => update({ school: v })),
        ", majoring in ",
        textField("Major", settings.major, "your major", (v) => update({ major: v })),
        ", second major ",
        textField("Second major", settings.secondMajor, "none", (v) => update({ secondMajor: v })),
        ". I'm bidding for ",
        select("Term being bid for", settings.termIndex, Object.entries(meta.targets).map(([index, name]) => [index, name]), (v) => update({ termIndex: Number(v) })),
        " with e$",
        h("input", {
            class: "inline inline--number",
            type: "number",
            inputmode: "numeric",
            min: 0,
            max: 999,
            step: 1,
            value: settings.budget,
            "aria-label": "Budget in e$",
            onchange: (event) => update({ budget: Number(event.target.value) || 0 })
        }),
        " to spend. My approach is ",
        select("Your approach to risk", riskLevel(settings.risk).id, RISK_LEVELS.map((level) => [level.id, level.name.toLowerCase()]), (v) => update({ risk: v })),
        "."
    );

    renderSummary();

    host.append(h("div", { class: "page" },
        h("section", { class: "ledger" },
            h("div", { class: "stub" },
                h("h1", { class: "title", text: "Who is bidding?" }),
                h("p", { class: "lede", text: "This shows which rounds each course is likely to open to you. It stays in this browser." })
            ),
            h("div", { class: "plotcol" },
                sentence,
                h("h2", { class: "heading space-top", text: "What this likely opens for you" }),
                h("table", { class: "plain" }, summaryBody),
                h("p", { class: "after-table", text: "This is a guide based on your school, because we have no list of modules under each major. You still get numbers for every window, so check BOSS for what you can really bid." }),
                h("a", { class: "button", href: "#/choose", text: "Find a course" })
            )
        )
    ));
}
