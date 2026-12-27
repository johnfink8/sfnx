// The web page sends no sampling of its own until the user changes it, so the server's model-card defaults apply to it.
// Runs the page's own functions, cut out of app.js:  node --test front/web_sampling.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const src = readFileSync(new URL("web/app.js", import.meta.url), "utf8");

function between(start, end) {
  const a = src.indexOf(start), b = src.indexOf(end, a);
  assert(a >= 0 && b > a, `app.js has no "${start}" ... "${end}"`);
  return src.slice(a, b);
}

const page = new Function("settings", `
  ${between("const DEFAULTS", "let settings")}
  ${between("function sharedDefaults", "async function saveShared")}
  const body = {};
  ${between("  if (!(settings.temperature > 0)) {", "  if (settings.seed)")}
  return { body, shared: sharedDefaults(settings) };`);
const sampling = (changed) => page({ thinking: "high", temperature: 1.0, top_p: 0.95, top_k: 20, max: "", seed: "", ...changed });

test("untouched sampling sends nothing", () => {
  for (const temperature of [1.0, 0.6]) { // the shown default, and the old stored one
    assert.deepEqual(sampling({ temperature }), { body: {}, shared: { reasoning_effort: "high" } });
  }
});

test("changed values are sent whole", () => {
  const { body, shared } = sampling({ temperature: 0.3 });
  assert.deepEqual(body, { temperature: 0.3, top_p: 0.95, top_k: 20 });
  assert.equal(shared.temperature, 0.3);
  assert.deepEqual(sampling({ top_k: 40 }).body, { temperature: 1.0, top_p: 0.95, top_k: 40 });
  assert.equal(sampling({ temperature: 0.6, top_p: 0.9 }).body.temperature, 0.6);
});

test("zero is greedy", () => {
  const { body, shared } = sampling({ temperature: 0 });
  assert.deepEqual(body, { temperature: 0 });
  assert.equal(shared.temperature, 0);
});

test("the old default is shown as the new one", () => {
  assert.match(src, /if \(samplingUntouched\(settings\)\) settings\.temperature = DEFAULTS\.temperature;/);
  assert.doesNotMatch(src, /temperature: 0\.6/);
});
