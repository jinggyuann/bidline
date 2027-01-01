// The motion system. Every animated value in the app goes through this file.
// Durations and easings live in css/tokens.css so CSS and JS share one vocabulary.

function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

export function reduced() {
    return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

export function duration(name) {
    return parseFloat(cssVar(`--d-${name}`)) || 1;
}

// Solves a CSS cubic-bezier so JS tweens land on the same curve as CSS transitions.
function bezier(x1, y1, x2, y2) {
    const cx = 3 * x1;
    const bx = 3 * (x2 - x1) - cx;
    const ax = 1 - cx - bx;
    const cy = 3 * y1;
    const by = 3 * (y2 - y1) - cy;
    const ay = 1 - cy - by;
    const sampleX = (t) => ((ax * t + bx) * t + cx) * t;
    const sampleY = (t) => ((ay * t + by) * t + cy) * t;
    const slopeX = (t) => (3 * ax * t + 2 * bx) * t + cx;
    return (x) => {
        let t = x;
        for (let i = 0; i < 6; i += 1) {
            const error = sampleX(t) - x;
            const slope = slopeX(t);
            if (Math.abs(error) < 1e-4 || Math.abs(slope) < 1e-6) {
                break;
            }
            t -= error / slope;
        }
        return sampleY(t);
    };
}

function easing(name) {
    const parts = cssVar(`--e-${name}`).match(/[\d.]+/g).map(Number);
    return bezier(parts[0], parts[1], parts[2], parts[3]);
}

// A set of named numbers that move together. Retargeting mid-flight starts from
// wherever the values are now, so rapid input changes never jump.
export function createLive(initial, onFrame) {
    const current = { ...initial };
    let frame = null;

    function stop() {
        if (frame !== null) {
            cancelAnimationFrame(frame);
            frame = null;
        }
    }

    function to(target, durationName = "settle", easingName = "settle") {
        stop();
        const span = duration(durationName);
        // A hidden tab never paints, so a tween there would never finish.
        if (reduced() || document.hidden || span <= 1) {
            Object.assign(current, target);
            onFrame(current);
            return;
        }
        const from = { ...current };
        const ease = easing(easingName);
        const start = performance.now();

        function step(now) {
            const progress = Math.min(1, (now - start) / span);
            const eased = ease(progress);
            for (const key of Object.keys(target)) {
                current[key] = from[key] + (target[key] - from[key]) * eased;
            }
            onFrame(current);
            frame = progress < 1 ? requestAnimationFrame(step) : null;
        }

        frame = requestAnimationFrame(step);
    }

    // Direct manipulation: the value follows the finger with no easing.
    function set(values) {
        stop();
        Object.assign(current, values);
        onFrame(current);
    }

    return { current, to, set, stop };
}

// An animation's `finished` promise can stall when a tab isn't painting. Routing
// must never depend on it, so every wait also has a timer.
function finishedOrTimedOut(animation, name) {
    return Promise.race([
        animation.finished.catch(() => {}),
        new Promise((resolve) => {
            setTimeout(resolve, duration(name) + 80);
        })
    ]);
}

// Screen change: the outgoing view leaves fast, the incoming one rises a little.
// This is the only entrance animation; charts do not animate on scroll.
// Resolves once the new view is in place. `entered` then marks the end of the entrance.
export async function swapView(host, build) {
    if (host.firstElementChild && !reduced()) {
        await finishedOrTimedOut(host.firstElementChild.animate(
            [{ opacity: 1 }, { opacity: 0 }],
            { duration: duration("quick"), easing: cssVar("--e-leave"), fill: "forwards" }
        ), "quick");
    }
    host.replaceChildren();
    build(host);
    if (!reduced() && host.firstElementChild) {
        const entrance = host.firstElementChild.animate(
            [
                { opacity: 0, transform: "translateY(6px)" },
                { opacity: 1, transform: "none" }
            ],
            { duration: duration("travel"), easing: cssVar("--e-settle") }
        );
        return { entered: finishedOrTimedOut(entrance, "travel") };
    }
    return { entered: Promise.resolve() };
}

// Quiet cross-fade used when a chart's rows change and cannot be interpolated.
export function fadeIn(element) {
    if (reduced()) {
        return;
    }
    element.animate(
        [{ opacity: 0.25 }, { opacity: 1 }],
        { duration: duration("settle"), easing: cssVar("--e-settle") }
    );
}
