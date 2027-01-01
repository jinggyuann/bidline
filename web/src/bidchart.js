// The result page's one main chart: chance of getting in against bid.
// One line, the likely min and median named on the chart, one draggable bid marker.
// It's used on Result and Replay, and it reads the model through what it's given.

import { chanceText, clamp, h, majorStep, makeX, money, moneyWhole, observeWidth, percent, s, ticks } from "./dom.js";

const LEFT = 48;
const RIGHT = 16;
const TOP = 44;
const BOTTOM = 42;
const STEPS = 90;

export function createBidChart(host, { domain, label, onBid }) {
    let x = makeX(domain, 800, LEFT, RIGHT);
    let height = 320;
    let state = null;
    let chances = null;
    let reader = null;
    let actuals = null;

    const plotTop = TOP;
    const plotBottom = () => height - BOTTOM;
    const y = (chance) => plotBottom() - chance * (plotBottom() - plotTop);

    const bids = Array.from({ length: STEPS + 1 }, (_, index) => domain[0] + ((domain[1] - domain[0]) * index) / STEPS);

    const svg = s("svg", { class: "bid-chart__svg", "aria-hidden": "true" });
    const band = s("rect", { class: "b-band" });
    const bandText = s("text", { class: "b-band-text", "text-anchor": "middle" });
    const axes = s("g");
    const minLine = s("line", { class: "b-marker b-marker--min" });
    const medianLine = s("line", { class: "b-marker b-marker--median" });
    const minLabel = s("text", { class: "b-label" });
    const medianLabel = s("text", { class: "b-label" });
    const actualGroup = s("g", { class: "b-actuals", visibility: "hidden" });
    const curve = s("path", { class: "b-curve" });
    const curveLabel = s("text", { class: "b-curve-label", "text-anchor": "end", text: "Your chance at each bid" });
    const bidLine = s("line", { class: "b-bid" });
    const dot = s("circle", { class: "b-dot", r: 6 });
    const dotLabel = s("text", { class: "b-dot-label" });
    const tag = s("g", { class: "b-tag" });
    const tagBox = s("rect", { class: "b-tag__box", height: 24, rx: 3 });
    const tagFocus = s("rect", { class: "b-tag__focus", height: 32, rx: 5 });
    const tagText = s("text", { "text-anchor": "middle" });
    const tagLeft = s("path", { class: "b-tag__arrow" });
    const tagRight = s("path", { class: "b-tag__arrow" });
    tag.append(tagFocus, tagBox, tagText, tagLeft, tagRight);
    svg.append(band, bandText, axes, minLine, medianLine, bidLine, curve, curveLabel, actualGroup, minLabel, medianLabel, dot, dotLabel, tag);

    const input = h("input", {
        class: "bid-chart__input",
        type: "range",
        "aria-label": label,
        min: domain[0],
        max: domain[1],
        step: 0.1
    });
    input.addEventListener("input", () => onBid(Number(input.value)));
    input.addEventListener("focus", () => root.classList.add("is-focused"));
    input.addEventListener("blur", () => root.classList.remove("is-focused"));

    const root = h("div", { class: "bid-chart" }, svg, input);
    host.append(root);

    function drawAxes() {
        axes.replaceChildren();
        for (const chance of [0, 0.25, 0.5, 0.75, 1]) {
            axes.append(
                s("line", { class: "b-grid", x1: x.left, x2: x.right, y1: y(chance), y2: y(chance) }),
                s("text", { class: "b-tick", x: x.left - 8, y: y(chance) + 4, "text-anchor": "end", text: percent(chance) })
            );
        }
        for (const value of ticks(x, majorStep(x))) {
            axes.append(
                s("line", { class: "b-axis-tick", x1: x(value), x2: x(value), y1: plotBottom(), y2: plotBottom() + 5 }),
                s("text", { class: "b-tick", x: x(value), y: plotBottom() + 19, "text-anchor": "middle", text: `e$${value}` })
            );
        }
        axes.append(
            s("line", { class: "b-axis", x1: x.left, x2: x.right, y1: plotBottom(), y2: plotBottom() }),
            s("text", { class: "b-axis-title", x: x.left, y: 13, text: "Chance of getting in" }),
            s("text", { class: "b-axis-title", x: x.right, y: height - 5, "text-anchor": "end", text: "Your bid" })
        );
    }

    function placeMarker(line, text, value, name, row, side) {
        const px = x(value);
        line.setAttribute("x1", px);
        line.setAttribute("x2", px);
        line.setAttribute("y1", row);
        line.setAttribute("y2", plotBottom());
        // Each label sits at the top of its line, away from the other marker.
        const room = 112;
        const toRight = side === "right" ? x.right - px > room : px - x.left < room;
        text.setAttribute("x", toRight ? px + 5 : px - 5);
        text.setAttribute("y", row + 4);
        text.setAttribute("text-anchor", toRight ? "start" : "end");
        text.textContent = `${name} ${moneyWhole(value)}`;
    }

    function draw() {
        if (!state || !chances) {
            return;
        }
        const left = x(state.minMid);
        const right = x(state.medMid);
        band.setAttribute("x", left);
        band.setAttribute("y", plotTop);
        band.setAttribute("width", Math.max(0, right - left));
        band.setAttribute("height", plotBottom() - plotTop);
        bandText.setAttribute("x", (left + right) / 2);
        bandText.setAttribute("y", plotTop + 15);
        bandText.textContent = right - left >= 160 ? "Between the min and median" : "Min to median";
        bandText.setAttribute("visibility", right - left >= 84 ? "visible" : "hidden");

        placeMarker(medianLine, medianLabel, state.medMid, "Likely median", 16, "right");
        placeMarker(minLine, minLabel, state.minMid, "Likely min", 32, "left");

        curve.setAttribute("d", bids.map((bid, index) => `${index ? "L" : "M"}${x(bid).toFixed(1)} ${y(chances[index]).toFixed(1)}`).join(""));
        curveLabel.setAttribute("x", x.right);
        curveLabel.setAttribute("y", y(chances[STEPS]) + 16);
        curveLabel.setAttribute("visibility", x.width > 480 ? "visible" : "hidden");

        const px = x(state.bid);
        const chance = reader(state.bid);
        bidLine.setAttribute("x1", px);
        bidLine.setAttribute("x2", px);
        bidLine.setAttribute("y1", plotTop);
        bidLine.setAttribute("y2", plotBottom());
        dot.setAttribute("cx", px);
        dot.setAttribute("cy", y(chance));
        const onRight = px < x.width - 70;
        dotLabel.setAttribute("x", onRight ? px + 12 : px - 12);
        dotLabel.setAttribute("y", y(chance) + 20);
        dotLabel.setAttribute("text-anchor", onRight ? "start" : "end");
        dotLabel.textContent = chanceText(chance);

        const text = money(state.bid);
        const width = text.length * 7.7 + 34;
        const boxLeft = clamp(px - width / 2, x.left - 8, x.right + 12 - width);
        const boxTop = plotBottom() - 34;
        tagBox.setAttribute("x", boxLeft);
        tagBox.setAttribute("y", boxTop);
        tagBox.setAttribute("width", width);
        tagFocus.setAttribute("x", boxLeft - 4);
        tagFocus.setAttribute("y", boxTop - 4);
        tagFocus.setAttribute("width", width + 8);
        tagText.setAttribute("x", boxLeft + width / 2);
        tagText.setAttribute("y", boxTop + 16.5);
        tagText.textContent = text;
        tagLeft.setAttribute("d", `M${boxLeft + 11} ${boxTop + 8}l-4.5 4l4.5 4Z`);
        tagRight.setAttribute("d", `M${boxLeft + width - 11} ${boxTop + 8}l4.5 4l-4.5 4Z`);

        input.value = state.bid;
        input.setAttribute("aria-valuetext", `${money(state.bid)}, about ${chanceText(chance)} chance of getting in`);

        if (actuals) {
            const lines = [["Actual min", actuals.min], ["Actual median", actuals.median]].filter(([, value]) => value !== null);
            actualGroup.replaceChildren(...lines.flatMap(([name, value], index) => [
                s("line", { class: "b-actual-line", x1: x(value), x2: x(value), y1: plotTop, y2: plotBottom() }),
                s("text", {
                    class: "b-label b-label--halo",
                    x: x(value) + (x.right - x(value) > 110 ? 5 : -5),
                    y: plotBottom() - 62 - index * 16,
                    "text-anchor": x.right - x(value) > 110 ? "start" : "end",
                    text: `${name} ${moneyWhole(value)}`
                })
            ]));
            actualGroup.setAttribute("visibility", "visible");
        } else {
            actualGroup.setAttribute("visibility", "hidden");
        }
    }

    function layout(width) {
        height = width < 520 ? 290 : 340;
        x = makeX(domain, width, LEFT, RIGHT);
        svg.setAttribute("width", width);
        svg.setAttribute("height", height);
        svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
        root.style.setProperty("--plot-left", `${x.left}px`);
        root.style.setProperty("--plot-right", `${width - x.right}px`);
        root.style.setProperty("--plot-top", `${TOP}px`);
        root.style.setProperty("--plot-height", `${plotBottom() - TOP}px`);
        drawAxes();
        draw();
    }

    const disconnect = observeWidth(root, layout);

    return {
        bids,
        element: root,
        update(nextState, nextChances, chanceAt) {
            state = nextState;
            chances = nextChances;
            reader = chanceAt;
            draw();
        },
        focus() {
            input.focus();
        },
        lock(locked) {
            input.disabled = locked;
        },
        showActuals(values) {
            actuals = values;
            draw();
        },
        destroy: disconnect
    };
}
