// The proof charts. Each answers one plain question, on its own plain axes.
// Marks: thin marks, hairline axes, a surface ring on dots,
// tooltips that never gate a value, and a table twin beside every chart.

import { h, hideTip, majorStep, makeX, money, moneyWhole, observeWidth, s, showTip, ticks } from "./dom.js";

const ROW = 32;
const AXIS_BAND = 28;

function hitArea(hits, x, y, width, height, lines) {
    const hit = s("rect", { class: "c-hit", x, y, width, height });
    hit.addEventListener("pointermove", (event) => showTip(event, lines));
    hit.addEventListener("pointerleave", hideTip);
    hits.append(hit);
}

function niceTop(value) {
    return Math.ceil(value / 10) * 10;
}

// Lines over a few labelled steps, such as terms or windows.
// Each line is named directly at its last point, so no legend is needed.
export function trendChart(host, { labels, series, label }) {
    const all = series.flatMap((line) => line.values).filter((value) => value !== null);
    const top = Math.max(20, niceTop(Math.max(...all)));

    return observeWidth(host, (width) => {
        const left = 46;
        const right = width < 520 ? 74 : 104;
        const height = width < 520 ? 230 : 260;
        const plotTop = 12;
        const plotBottom = height - AXIS_BAND;
        const step = (width - left - right) / Math.max(labels.length - 1, 1);
        const px = (index) => (labels.length === 1 ? left + (width - left - right) / 2 : left + index * step);
        const y = (value) => plotBottom - (value / top) * (plotBottom - plotTop);

        const svg = s("svg", { class: "chart", width, height, viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label });
        const yStep = top > 150 ? 50 : top > 60 ? 20 : 10;
        for (let value = 0; value <= top; value += yStep) {
            svg.append(
                s("line", { class: "c-grid", x1: left, x2: width - right, y1: y(value), y2: y(value) }),
                s("text", { class: "c-tick", x: left - 8, y: y(value) + 4, "text-anchor": "end", text: `e$${value}` })
            );
        }
        const every = Math.max(1, Math.ceil(labels.length / Math.floor((width - left - right) / 62)));
        labels.forEach((text, index) => {
            if (index % every === 0 || index === labels.length - 1 && labels.length % every === 1) {
                svg.append(s("text", { class: "c-tick", x: px(index), y: height - 8, "text-anchor": "middle", text }));
            }
        });
        for (const line of series) {
            const points = line.values.map((value, index) => (value === null ? null : [px(index), y(value)]));
            let path = "";
            points.forEach((point, index) => {
                if (point) {
                    path += `${points[index - 1] ? "L" : "M"}${point[0].toFixed(1)} ${point[1].toFixed(1)}`;
                }
            });
            svg.append(s("path", { class: `c-trend c-trend--${line.kind}`, d: path }));
            for (const point of points.filter(Boolean)) {
                svg.append(s("circle", { class: `c-dot c-dot--${line.kind}`, cx: point[0], cy: point[1], r: 4.5 }));
            }
            const lastIndex = line.values.map((value) => value !== null).lastIndexOf(true);
            if (lastIndex >= 0) {
                svg.append(s("text", {
                    class: "c-end",
                    x: Math.min(points[lastIndex][0] + 9, width - right + 9),
                    y: points[lastIndex][1] + (line.kind === "median" ? -3 : 11),
                    text: `${line.name} ${moneyWhole(line.values[lastIndex])}`
                }));
            }
        }
        labels.forEach((text, index) => {
            const lines = series
                .filter((line) => line.values[index] !== null)
                .map((line) => `${line.name} ${money(line.values[index])}`);
            hitArea(svg, px(index) - Math.max(step, 24) / 2, 0, Math.max(step, 24), plotBottom, [lines.join(", ") || "No bids", text]);
        });
        host.replaceChildren(svg);
    });
}

// Plain bars: of all similar past sections, how many would each bid have won?
export function winBars(host, cases, rows) {
    const total = cases.length;
    const count = (bid) => cases.filter((item) => !item.filled || item.price <= bid).length;
    const list = h("div", { class: "win-bars", role: "list" });
    const parts = rows.map((row) => {
        const fill = h("span", { class: "win-bar__fill" });
        const text = h("span", { class: "win-bar__count" });
        list.append(h("div", { class: row.strong ? "win-bar win-bar--strong" : "win-bar", role: "listitem" },
            h("span", { class: "win-bar__name" }, row.name),
            h("span", { class: "win-bar__track", "aria-hidden": "true" }, fill),
            text
        ));
        return { row, fill, text };
    });
    host.replaceChildren(list);

    function update(bids) {
        for (const { row, fill, text } of parts) {
            const wins = count(bids[row.key]);
            fill.style.width = `${(wins / total) * 100}%`;
            text.textContent = `${wins.toLocaleString("en-SG")} of ${total.toLocaleString("en-SG")}, ${Math.round((wins / total) * 100)}%`;
        }
    }

    return { update, count };
}

// How close were past predictions? One row per past case, on its own e$ axis.
export function rangeRows(host, rows, label) {
    const top = Math.max(30, niceTop(Math.max(...rows.flatMap((row) => [row.hi, row.actual ?? 0]))));
    const domain = [10, Math.min(top, 300)];

    return observeWidth(host, (width) => {
        const gutter = 86;
        const narrow = width < 520;
        const x = makeX(domain, width, gutter, narrow ? 26 : 116);
        const rowHeight = narrow ? ROW + 16 : ROW;
        const height = rows.length * rowHeight + AXIS_BAND + 6;
        const plotBottom = height - AXIS_BAND;
        const svg = s("svg", { class: "chart", width, height, viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label });

        for (const value of ticks(x, majorStep(x))) {
            svg.append(
                s("line", { class: "c-grid", x1: x(value), x2: x(value), y1: 0, y2: plotBottom }),
                s("text", { class: "c-tick", x: x(value), y: height - 8, "text-anchor": "middle", text: `e$${value}` })
            );
        }
        rows.forEach((row, index) => {
            const y = index * rowHeight + 15;
            const miss = row.actual !== null && !row.inside;
            const gap = row.actual === null ? 0 : Math.max(row.lo - row.actual, row.actual - row.hi, 0);
            const verdict = row.actual === null ? "No bids" : miss ? `Off by e$${Math.ceil(gap)}` : "Inside";
            svg.append(
                s("text", { class: "c-rowlabel", x: 0, y: y + 4, text: row.label }),
                s("line", { class: "c-range", x1: x(row.lo), x2: x(row.hi), y1: y, y2: y })
            );
            if (row.actual !== null) {
                svg.append(s("path", {
                    class: miss ? "c-diamond c-diamond--miss" : "c-diamond",
                    d: `M${x(row.actual)} ${y - 6.5}l6.5 6.5l-6.5 6.5l-6.5 -6.5Z`
                }));
            }
            svg.append(s("text", {
                class: miss ? "c-note c-note--miss" : "c-note",
                x: narrow ? x.left : x.right + 16,
                y: narrow ? y + 20 : y + 4,
                text: verdict
            }));
            hitArea(svg, 0, y - rowHeight / 2 + 1, width, rowHeight, [
                row.actual === null ? "No bids" : `Actual ${money(row.actual)}`,
                `${row.label}, predicted ${moneyWhole(row.lo)} to ${moneyWhole(row.hi)}`
            ]);
        });
        host.replaceChildren(svg);
    });
}
