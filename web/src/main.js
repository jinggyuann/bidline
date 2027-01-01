// App shell: data, settings, routing and the theme toggle.

import { loadBundle } from "./data.js";
import { DEFAULT_RISK } from "./rules.js";
import { h } from "./dom.js";
import { swapView } from "./motion.js";
import { accuracyScreen } from "./screens/accuracy.js";
import { chooseScreen } from "./screens/choose.js";
import { courseScreen, coursesScreen, loadCourseRoute } from "./screens/course.js";
import { loadReplayRoute, replayScreen } from "./screens/replay.js";
import { loadResultRoute, resultScreen } from "./screens/result.js";
import { setupScreen } from "./screens/setup.js";

const SETTINGS_KEY = "bidline.settings.v2";
const DEFAULTS = {
    year: 3,
    school: "SCIS",
    major: "",
    secondMajor: "",
    termIndex: null,
    budget: 115,
    risk: DEFAULT_RISK
};

function readStored(key) {
    try {
        return localStorage.getItem(key);
    } catch (error) {
        return null;
    }
}

function writeStored(key, value) {
    try {
        localStorage.setItem(key, value);
    } catch (error) {
        /* Storage can be blocked. The app still works for this visit. */
    }
}

function parseStored() {
    try {
        return JSON.parse(readStored(SETTINGS_KEY)) ?? null;
    } catch (error) {
        return null;
    }
}

const stored = parseStored();
// Earlier versions saved the old BOSS labels.
const RENAMED_SCHOOLS = { SIS: "SCIS", LKCSOB: "LKCSB" };
if (stored && RENAMED_SCHOOLS[stored.school]) {
    stored.school = RENAMED_SCHOOLS[stored.school];
}

export const app = {
    bundle: null,
    settings: { ...DEFAULTS, ...stored },
    hasSettings: Boolean(stored),
    termName(index) {
        return app.bundle.meta.termNames[index];
    },
    access() {
        return { ...app.settings, termName: app.termName(app.settings.termIndex) };
    },
    saveSettings(next) {
        Object.assign(app.settings, next);
        app.hasSettings = true;
        writeStored(SETTINGS_KEY, JSON.stringify(app.settings));
        renderYou();
    },
    announce(message) {
        document.getElementById("announce").textContent = message;
    },
    go(path) {
        location.hash = path;
    },
    cleanup: null
};

function renderYou() {
    const { year, school, budget } = app.settings;
    const link = document.getElementById("you-link");
    link.textContent = `Year ${year}, ${school}, e$${budget}`;
    link.setAttribute("aria-label", `Year ${year}, ${school}, e$${budget}: change settings`);
}

function theme() {
    const set = document.documentElement.dataset.theme;
    if (set) {
        return set;
    }
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function renderThemeButton() {
    const button = document.getElementById("theme-toggle");
    const next = theme() === "dark" ? "Light" : "Dark";
    button.textContent = next;
    button.setAttribute("aria-label", `Switch to ${next.toLowerCase()} theme`);
}

document.getElementById("theme-toggle").addEventListener("click", () => {
    const next = theme() === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    writeStored("bidline.theme", next);
    renderThemeButton();
});

function parseRoute() {
    const raw = location.hash.replace(/^#\/?/, "");
    const [path, query] = raw.split("?");
    const parts = path.split("/").filter(Boolean);
    return { name: parts[0] || "", arg: parts[1] ? decodeURIComponent(parts[1]) : undefined, query: new URLSearchParams(query || "") };
}

const ROUTES = {
    setup: { nav: null, title: "Settings", build: setupScreen },
    choose: { nav: "bid", title: "Choose a section", build: chooseScreen },
    result: { nav: "bid", title: "Your bid", load: loadResultRoute, build: resultScreen },
    replay: { nav: "replay", title: "Replay a past term", load: loadReplayRoute, build: replayScreen },
    courses: { nav: "courses", title: "Courses", build: coursesScreen },
    course: { nav: "courses", title: "Course profile", load: loadCourseRoute, build: courseScreen },
    accuracy: { nav: "accuracy", title: "How accurate is this", build: accuracyScreen }
};

function errorView(host, error, retry) {
    host.append(h("div", { class: "page" },
        h("h1", { class: "title", text: "That page didn't load" }),
        h("p", { class: "lede", text: error.message }),
        h("button", { class: "button space-top", type: "button", text: "Try again", onclick: retry })
    ));
}

let renderCount = 0;

async function render() {
    // A hash change can arrive before the bundle has loaded.
    if (!app.bundle) {
        return;
    }
    const route = parseRoute();
    const entry = ROUTES[route.name];
    if (!entry) {
        location.replace(app.hasSettings ? "#/choose" : "#/setup");
        return;
    }
    renderCount += 1;
    const thisRender = renderCount;
    if (app.cleanup) {
        app.cleanup();
        app.cleanup = null;
    }
    document.title = `${entry.title}, Bidline`;
    document.querySelectorAll("[data-nav]").forEach((link) => {
        if (link.dataset.nav === entry.nav) {
            link.setAttribute("aria-current", "page");
        } else {
            link.removeAttribute("aria-current");
        }
    });
    const main = document.getElementById("main");
    main.classList.remove("is-settled");
    main.classList.add("is-loading");

    let loaded = null;
    let failure = null;
    try {
        loaded = entry.load ? await entry.load(app, route) : null;
    } catch (error) {
        failure = error;
    }
    if (thisRender !== renderCount) {
        return;
    }

    const { entered } = await swapView(main, (host) => {
        if (thisRender !== renderCount) {
            return;
        }
        if (failure) {
            errorView(host, failure, render);
            return;
        }
        app.cleanup = entry.build(host, app, route, loaded) || null;
    });
    main.classList.remove("is-loading");
    // Marks the end of all motion on arrival. Audits and tests wait for this.
    entered.then(() => {
        if (thisRender === renderCount) {
            main.classList.add("is-settled");
        }
    }).catch(() => {});
    if (thisRender === renderCount) {
        window.scrollTo(0, 0);
        // Focus the page heading, so a screen reader announces where it landed.
        const heading = main.querySelector("h1");
        if (heading) {
            heading.setAttribute("tabindex", "-1");
            heading.focus({ preventScroll: true });
        } else {
            main.focus({ preventScroll: true });
        }
    }
}

// The skip link must not reach the hash router, or it would leave the page.
document.getElementById("skip-link").addEventListener("click", (event) => {
    event.preventDefault();
    document.getElementById("main").focus();
});

window.addEventListener("hashchange", render);

async function start() {
    try {
        app.bundle = await loadBundle();
    } catch (error) {
        errorView(document.getElementById("main"), error, () => location.reload());
        return;
    }
    const terms = Object.keys(app.bundle.meta.targets).map(Number);
    if (!terms.includes(app.settings.termIndex)) {
        app.settings.termIndex = terms[0];
    }
    renderYou();
    renderThemeButton();
    render();
}

start();
