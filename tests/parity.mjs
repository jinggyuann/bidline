// Runs the browser model on the Python fixtures and prints its answers.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { bidForChance, predict, priceRange, scenarioFeatures, typical, winChance } from "../web/src/model.js";

const root = resolve(import.meta.dirname, "..");
const data = resolve(root, "web/public/data");
const bundle = JSON.parse(readFileSync(resolve(data, "bundle.json"), "utf8"));
bundle.models = JSON.parse(readFileSync(resolve(data, "models.json"), "utf8"));
const fixtures = JSON.parse(readFileSync(resolve(root, "tests/fixtures/parity.json"), "utf8"));
const bids = [10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150];
const chances = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95];

const answers = fixtures.map(({ scenario, target: term }) => {
    const course = JSON.parse(readFileSync(resolve(data, "courses", `${scenario.course}.json`), "utf8"));
    const target = course.targets[String(term)];
    const row = scenarioFeatures(scenario, target.lookups, target.prof, term, bundle.meta);
    const result = predict(bundle, row);
    return {
        p_fill: result.fill,
        chance: Object.fromEntries(bids.map((bid) => [String(bid), winChance(result, bid)])),
        bid: Object.fromEntries(chances.map((chance) => [String(chance), bidForChance(result, chance)])),
        min: typical(result, "min"),
        median: typical(result, "median"),
        min_range: priceRange(result, "min", 0.8),
        median_range: priceRange(result, "median", 0.8),
    };
});
process.stdout.write(JSON.stringify(answers));
