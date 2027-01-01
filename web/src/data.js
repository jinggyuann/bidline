// Loads the exported JSON from public/data/. Each file is fetched once.

const BASE = "public/data";
const cache = new Map();

async function getJson(path) {
    if (!cache.has(path)) {
        cache.set(path, fetch(`${BASE}/${path}`).then((response) => {
            if (!response.ok) {
                throw new Error(`Could not load ${path} (${response.status})`);
            }
            return response.json();
        }));
    }
    try {
        return await cache.get(path);
    } catch (error) {
        // A failed fetch must be retryable, so it isn't left in the cache.
        cache.delete(path);
        throw error;
    }
}

export function loadBundle() {
    return getJson("bundle.json");
}

// The fitted models are the largest file, so they load with the first Result page.
export async function loadModels(bundle) {
    bundle.models ??= await getJson("models.json");
    return bundle;
}

export function loadCourse(code) {
    return getJson(`courses/${encodeURIComponent(code)}.json`);
}

export function loadComparables(bucket) {
    return getJson(`comparables/${bucket.replaceAll(" ", "-")}.json`);
}

export function loadReplay(termIndex) {
    return getJson(`replay/${termIndex}.json`);
}

// Rows arrive as arrays beside a list of column names.
export function rowsToObjects({ columns, rows }) {
    return rows.map((row) => Object.fromEntries(columns.map((name, index) => [name, row[index]])));
}
