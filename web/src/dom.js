// Small DOM and number helpers. All text goes in through textContent.

const SVG_NS = "http://www.w3.org/2000/svg";

export function h(tag, attrs = {}, ...children) {
    const element = document.createElement(tag);
    applyAttrs(element, attrs);
    element.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
    return element;
}

export function s(tag, attrs = {}, ...children) {
    const element = document.createElementNS(SVG_NS, tag);
    applyAttrs(element, attrs);
    element.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
    return element;
}

function applyAttrs(element, attrs) {
    for (const [key, value] of Object.entries(attrs)) {
        if (value === null || value === undefined || value === false) {
            continue;
        }
        if (key === "class") {
            element.setAttribute("class", value);
        } else if (key.startsWith("on") && typeof value === "function") {
            element.addEventListener(key.slice(2).toLowerCase(), value);
        } else if (key === "text") {
            element.textContent = value;
        } else if (value === true) {
            element.setAttribute(key, "");
        } else {
            element.setAttribute(key, value);
        }
    }
}

export function money(value) {
    return `e$${value.toFixed(2)}`;
}

// e$10 is the legal floor, not a prediction, so it isn't quoted as the low end.
export function likelyRange(low, high) {
    return low <= 10.005 ? `likely ${moneyWhole(high)} or less` : `likely between ${moneyWhole(low)} and ${moneyWhole(high)}`;
}

export function moneyWhole(value) {
    return `e$${Math.round(value)}`;
}

export function percent(value) {
    return `${Math.round(value * 100)}%`;
}

// A chance is never shown as certain, in either direction.
export function chanceText(value) {
    return `${Math.min(99, Math.max(1, Math.round(value * 100)))}%`;
}

export function shortTerm(term) {
    return term.slice(2);
}

export function makeX(domain, width, gutter, right = 26) {
    const span = domain[1] - domain[0];
    const plot = Math.max(10, width - gutter - right);
    // Marks past the end of the scale sit at its edge. Their true value stays in
    // the label and the table, so a very high price can't push the chart out of shape.
    const scale = (value) => gutter + ((Math.min(Math.max(value, domain[0]), domain[1]) - domain[0]) / span) * plot;
    scale.domain = domain;
    scale.left = gutter;
    scale.right = gutter + plot;
    scale.width = width;
    scale.pxPerUnit = plot / span;
    scale.invert = (px) => domain[0] + ((px - gutter) / plot) * span;
    return scale;
}

export function clamp(value, low, high) {
    return Math.min(high, Math.max(low, value));
}

// Two gutters only, so every chart on a screen shares the same plot edges.
export function gutterFor(width) {
    return width < 520 ? 62 : 84;
}

export function majorStep(x) {
    return x.pxPerUnit * 10 >= 44 ? 10 : 20;
}

export function ticks(x, step) {
    const out = [];
    const first = Math.ceil(x.domain[0] / step) * step;
    for (let v = first; v <= x.domain[1] + 1e-6; v += step) {
        out.push(v);
    }
    return out;
}

// Redraws must not run inside the observer's own delivery: drawing a chart changes
// the page's size, which feeds straight back into the observer as a layout loop.
// So each width change is handed to a timer, and only the latest one is drawn.
export function observeWidth(element, callback) {
    let last = 0;
    let timer = null;
    const observer = new ResizeObserver(([entry]) => {
        const width = Math.round(entry.contentRect.width);
        if (width && width !== last) {
            last = width;
            clearTimeout(timer);
            timer = setTimeout(() => callback(last), 0);
        }
    });
    observer.observe(element);
    return () => {
        clearTimeout(timer);
        observer.disconnect();
    };
}

export function tableTwin(summary, headers, rows, label = summary) {
    return h("details", { class: "twin" },
        h("summary", { text: summary }),
        h("div", { class: "twin__scroll", tabindex: "0", role: "region", "aria-label": label },
            h("table", {},
                h("thead", {}, h("tr", {}, headers.map((text) => h("th", { scope: "col", text })))),
                h("tbody", {}, rows.map((row) => h("tr", {}, row.map((text) => h("td", { text: String(text) })))))
            )
        )
    );
}

const tip = h("div", { class: "tip", "aria-hidden": "true", hidden: true });

export function showTip(event, lines) {
    if (!tip.isConnected) {
        document.body.append(tip);
    }
    tip.replaceChildren(
        ...lines.map((line, index) => h("div", { class: index === 0 ? "tip__value" : "tip__label", text: line }))
    );
    tip.hidden = false;
    const box = tip.getBoundingClientRect();
    const left = clamp(event.clientX + 14, 8, window.innerWidth - box.width - 8);
    const top = event.clientY - box.height - 12;
    tip.style.transform = `translate(${left}px, ${top < 8 ? event.clientY + 16 : top}px)`;
}

export function hideTip() {
    tip.hidden = true;
}

// A tooltip must be dismissible without moving the pointer (WCAG 1.4.13).
document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
        hideTip();
    }
});
