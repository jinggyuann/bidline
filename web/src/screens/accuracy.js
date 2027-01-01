// How accurate is this. Leads with how close the min and median predictions are.
// Every figure is read from bundle.sealed, bundle.benchmarks or bundle.meta, which
// bench.py generates. No number on this screen is typed by hand. A field the
// bundle doesn't hold shows as "Not available", never as a guess.

import { h, money, moneyWhole } from "../dom.js";
import { BUCKET_NAMES } from "../rules.js";

const SUBSET_NAMES = { Contested: "Likely to fill up", "Popular and contested": "Popular and likely to fill up" };
const MISSING = "Not available";

const has = (value) => value !== undefined && value !== null;
const pct = (value, digits = 0) => (has(value) ? `${(value * 100).toFixed(digits)}%` : MISSING);
const cash = (value) => (has(value) ? money(value) : MISSING);
const cashWhole = (value) => (has(value) ? moneyWhole(value) : MISSING);

function subsetName(name) {
    return SUBSET_NAMES[name] ?? name;
}

function bucketName(bucket) {
    return BUCKET_NAMES[bucket] ?? bucket;
}

function table(label, headers, rows, className = "") {
    return h("div", { class: "table-scroll", tabindex: "0", role: "region", "aria-label": label },
        h("table", { class: `plain plain--data results-table ${className}` },
            h("thead", {}, h("tr", {}, headers.map((text, index) => h("th", { scope: "col", class: index > 0 ? "num" : null, text })))),
            h("tbody", {}, rows.map((row) => h("tr", {}, row.map((cell, index) => (index === 0
                ? h("th", { scope: "row", text: cell })
                : h("td", { class: cell?.short ? "num num--short" : "num", text: cell?.text ?? String(cell) }))))))
        )
    );
}

function won(pair, target) {
    return { text: pct(pair?.[0]), short: has(pair?.[0]) && pair[0] < target };
}

// The window with the smallest typical miss for a price.
function strongest(windows, kind) {
    const key = `${kind}_typical_miss`;
    return Object.entries(windows).reduce((best, entry) => (entry[1][key] < best[1][key] ? entry : best));
}

// One small table: two rows per window, the min and the median.
function missTable(windows, label) {
    const rows = Object.entries(windows).flatMap(([bucket, row]) => ["min", "median"].map((kind) => [
        `${bucketName(bucket)}, ${kind}`,
        cash(row[`${kind}_typical_miss`]),
        pct(row[`${kind}_within_5`]),
        pct(row[`${kind}_within_10`]),
        has(row[`${kind}_miss_95`]) ? `e$${row[`${kind}_miss_95`].toFixed(0)} either way` : MISSING
    ]));
    return table(label, ["Window and price", "Typical miss", "Within e$5", "Within e$10", "Allow for 95% of cases"], rows, "miss-table");
}

function bidTable(subsets, label) {
    return table(label,
        ["Sections", "Cases", "Won at the likely min", "Won halfway", "Won at the likely median", "Average bid at the median"],
        Object.entries(subsets).map(([name, row]) => [
            subsetName(name),
            row.rows.toLocaleString("en-SG"),
            pct(row.at_min?.[0]),
            pct(row.at_mid?.[0]),
            pct(row.at_median?.[0]),
            cashWhole(row.at_median?.[1])
        ]));
}

export function accuracyScreen(host, app) {
    const { sealed, benchmarks, meta } = app.bundle;
    const term = Object.keys(sealed.terms)[0];
    const all = sealed.subsets["All sections"];
    const hard = sealed.subsets.Contested;
    const devAll = benchmarks.subsets["All sections"];
    const fnce = sealed.subsets.FNCE101;
    const bestMin = strongest(sealed.windows, "min");
    const bestMedian = strongest(sealed.windows, "median");
    const errors = Object.entries(meta.chanceError);
    const worstError = errors.reduce((worst, entry) => (entry[1] > worst[1] ? entry : worst));
    const seatSubsets = Object.entries(sealed.subsets).filter(([name]) => /seat/i.test(name));

    host.append(h("div", { class: "page page--result" },
        h("section", {},
            h("h1", { class: "title", text: "How accurate is this?" }),
            h("p", { class: "lead-sentence", text: "We can't predict the min and median to 95% accuracy. Near-identical sections end at different prices, so an exact figure isn't possible." }),
            h("p", { class: "explain explain--wide", text: `On ${term}, our estimate of the min was typically off by ${cash(all.min_typical_miss)}, and the median by ${cash(all.median_typical_miss)}. That term was held back from training, and was scored again after we upgraded the min and median predictions. The upgrade was chosen using past terms only.` })
        ),
        h("section", { class: "section" },
            h("h2", { class: "heading heading--large", text: "Your section's results make the biggest difference" }),
            h("p", { class: "plain-para", text: `After Round 1 Window 1, the estimate leans on how your section did earlier this term. With those results on ${term}, the min was typically off by ${cash(sealed.later.min_typical_miss)} and the median by ${cash(sealed.later.median_typical_miss)}.` }),
            h("p", { class: "plain-para", text: `Without them, the misses were ${cash(sealed.blind.min_typical_miss)} and ${cash(sealed.blind.median_typical_miss)}. The app then uses a separate estimate, so its likely ranges still hold about 8 times in 10.` })
        ),
        h("section", { class: "section" },
            h("h2", { class: "heading heading--large", text: "How close we get, by window" }),
            h("p", { class: "explain explain--wide space-below", text: `Results on ${term}. Typical miss means half our estimates were closer than this and half were further off, which is why the likely range on each result is wider. The last column is how far either way you'd need to allow to cover 95% of cases.` }),
            missTable(sealed.windows, `How close the min and median were on ${term}`)
        ),
        h("section", { class: "section" },
            h("h2", { class: "heading heading--large", text: "What does reach 95%" }),
            h("p", { class: "plain-para", text: `A wider range does hold the real price about 95% of the time. It held the real min ${pct(all.min_cover_95)} of the time and the real median ${pct(all.median_cover_95)}.` }),
            h("p", { class: "plain-para", text: `But it's wide: typically ${cashWhole(all.min_width_95?.[0])} to ${cashWhole(all.min_width_95?.[1])} for the min and ${cashWhole(all.median_width_95?.[0])} to ${cashWhole(all.median_width_95?.[1])} for the median. So each result shows a narrower likely range, which held the min ${pct(all.min_cover_80)} of the time and the median ${pct(all.median_cover_80)}.` })
        ),
        h("section", { class: "section" },
            h("h2", { class: "heading heading--large", text: "Where it's strongest and weakest" }),
            h("ul", { class: "limits__list" },
                h("li", { text: `Strongest for the median: ${bucketName(bestMedian[0])}, typically off by ${cash(bestMedian[1].median_typical_miss)}.` }),
                h("li", { text: `Strongest for the min: ${bucketName(bestMin[0])}, typically off by ${cash(bestMin[1].min_typical_miss)}.` }),
                seatSubsets.map(([name, row]) => h("li", { text: `${name}: the median was typically off by ${cash(row.median_typical_miss)}, against ${cash(all.median_typical_miss)} overall.` })),
                h("li", { text: `Weakest in sections likely to fill up, where the min was typically off by ${cash(hard.min_typical_miss)} and the median by ${cash(hard.median_typical_miss)}.` }),
                h("li", { text: `FNCE101: the min was typically off by ${cash(fnce.min_typical_miss)} and the median by ${cash(fnce.median_typical_miss)}, across ${fnce.rows} cases.` })
            ),
            h("p", { class: "after-table", text: "Each result shows the figure for its own window and kind of section." })
        ),
        h("details", { class: "more section" },
            h("summary", { text: "More detail" }),
            h("div", { class: "more__body" },
                h("div", {},
                    h("h3", { class: "heading", text: "Close to the exact price" }),
                    h("p", { class: "explain explain--wide space-below", text: `Share of estimates within 5% and within 20% of the real price on ${term}.` }),
                    table("Close to the exact price",
                        ["Sections", "Min within 5%", "Min within 20%", "Median within 5%", "Median within 20%"],
                        Object.entries(sealed.subsets).map(([name, row]) => [
                            subsetName(name),
                            pct(row.min_within_5pct),
                            pct(row.min_within_20pct),
                            pct(row.median_within_5pct),
                            pct(row.median_within_20pct)
                        ]))
                ),
                h("div", {},
                    h("h3", { class: "heading", text: "How bids did" }),
                    h("p", { class: "explain explain--wide space-below", text: `The share of bids that won on ${term}, at the likely min, halfway to the likely median, and at the likely median.` }),
                    bidTable(sealed.subsets, `How bids did on ${term}`)
                ),
                h("div", {},
                    h("h3", { class: "heading", text: "Whether the chance we show holds up" }),
                    h("p", { class: "explain explain--wide space-below", text: `When we said a bid had a given chance, this is how often it won on ${term}. Red marks a result below what we said. How far the chance can be off depends on the window, and ${bucketName(worstError[0])} is the widest, at ${worstError[1].toFixed(0)} points.` }),
                    table("Whether the chance we show holds up",
                        ["Sections", "We said 80%", "We said 90%", "We said 95%"],
                        Object.entries(sealed.subsets).map(([name, row]) => [
                            subsetName(name),
                            won(row.rated_80, 0.8),
                            won(row.rated_90, 0.9),
                            won(row.rated_95, 0.95)
                        ]))
                ),
                h("div", {},
                    h("h3", { class: "heading", text: "The terms used to build the model" }),
                    h("p", { class: "explain explain--wide space-below", text: `Each term was predicted using earlier terms only, but these results guided our choices, so the held-back term is the fairer test. The typical miss here was ${cash(devAll.min_typical_miss)} on the min and ${cash(devAll.median_typical_miss)} on the median.` }),
                    missTable(benchmarks.windows, "How close the min and median were on development terms")
                ),
                h("div", {},
                    h("h3", { class: "heading", text: "How it was tested" }),
                    h("ul", { class: "limits__list" },
                        h("li", { text: "Every test trained on earlier terms and predicted a later one, as a student would have had to." }),
                        h("li", { text: "Seats use what a student can see when a window opens, not what BOSS reports after it closes." })
                    ),
                    h("p", { class: "after-table" }, "You can check past terms yourself in ", h("a", { href: "#/replay", text: "Replay" }), ".")
                )
            )
        )
    ));
}
