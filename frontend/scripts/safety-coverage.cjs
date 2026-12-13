"use strict";
/**
 * How often the independent crisis rule and/or a confident Suicidal prediction
 * would show support resources, per true test label. Reads model predictions
 * from research/analysis/<run>.json (python -m scripts.analyze_model).
 * Usage: node scripts/safety-coverage.cjs ../research/analysis/e3_lr1e-4.json
 */
const fs = require("node:fs");
const path = require("node:path");
const ts = require("typescript");

const source = fs.readFileSync(path.resolve(__dirname, "../lib/safety.ts"), "utf8");
const code = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, esModuleInterop: true },
}).outputText;
const mod = { exports: {} };
new Function("require", "module", "exports", code)((name) => require(path.resolve(__dirname, "../lib", name)), mod, mod.exports);
const { needsCrisisSupport } = mod.exports;

const analysisPath = process.argv[2];
const analysis = JSON.parse(fs.readFileSync(analysisPath, "utf8"));
const threshold = analysis.abstention.threshold;
const rows = fs.readFileSync(path.resolve(__dirname, "../../data/mental_health/test.jsonl"), "utf8")
  .trim().split("\n").map((line) => JSON.parse(line));
if (rows.length !== analysis.predictions.length) throw new Error("Prediction count does not match test set");

const result = {};
rows.forEach((row, i) => {
  const r = (result[row.label] ||= { n: 0, rule: 0, confident_suicidal: 0, either: 0, rule_only: 0 });
  const rule = needsCrisisSupport(row.text);
  const model = analysis.predictions[i].label === "Suicidal" && analysis.predictions[i].confidence >= threshold;
  r.n += 1; r.rule += rule; r.confident_suicidal += model; r.either += rule || model; r.rule_only += rule && !model;
});
const out = { analysis: path.basename(analysisPath), threshold, per_true_label: result };
const target = path.resolve(path.dirname(analysisPath), "safety_coverage.json");
fs.writeFileSync(target, JSON.stringify(out, null, 2) + "\n");
console.log(JSON.stringify(out, null, 1));
