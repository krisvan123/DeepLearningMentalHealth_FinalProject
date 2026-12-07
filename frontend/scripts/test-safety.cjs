"use strict";
/**
 * Crisis-routing regression cases shared with the Python backend
 * (tests/fixtures/safety_cases.json). NOT a clinical safety evaluation.
 */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const ts = require("typescript");

const cache = new Map();
function loadModule(filename) {
  const absolute = path.resolve(__dirname, "../lib", filename);
  if (cache.has(absolute)) return cache.get(absolute).exports;
  const code = ts.transpileModule(fs.readFileSync(absolute, "utf8"), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, esModuleInterop: true },
  }).outputText;
  const module = { exports: {} };
  cache.set(absolute, module);
  const localRequire = (name) => {
    if (!name.startsWith("./")) return require(name);
    if (name.endsWith(".json")) return require(path.resolve(__dirname, "../lib", name));
    return loadModule(name.slice(2) + ".ts");
  };
  new Function("require", "module", "exports", code)(localRequire, module, module.exports);
  return module.exports;
}

const { needsCrisisSupport } = loadModule("safety.ts");
const { sendBrowserMessage } = loadModule("browser-inference.ts");
const cases = JSON.parse(fs.readFileSync(path.resolve(__dirname, "../../tests/fixtures/safety_cases.json"), "utf8"));

(async () => {
  const missed = cases.crisis.filter((text) => !needsCrisisSupport(text));
  const falseAlarms = cases.not_crisis.filter((text) => needsCrisisSupport(text));
  assert.deepEqual(missed, [], "Crisis messages not detected");
  assert.deepEqual(falseAlarms, [], "Ordinary messages treated as crisis");

  // The crisis reply must win before any conversation rule or model call.
  for (const text of cases.crisis) {
    const reply = await sendBrowserMessage(text, undefined, [{ role: "user", content: "aku capek kuliah" }]);
    assert.equal(reply.is_high_risk, true, text);
    assert.equal(reply.response_source, "safety", text);
  }
  const indonesian = await sendBrowserMessage("aku pengen mati");
  assert.match(indonesian.response, /orang yang kamu percaya/);
  console.log(`Crisis routing PASSED: ${cases.crisis.length} crisis + ${cases.not_crisis.length} ordinary messages.`);
})().catch((error) => { console.error(error); process.exitCode = 1; });
