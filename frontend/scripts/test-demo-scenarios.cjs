"use strict";
/** Every ready-made demo conversation must run to its end with sensible, non-repeating replies. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const ts = require("typescript");

const lib = path.resolve(__dirname, "../lib");
const cache = {};
function load(name) {
  if (name.endsWith(".json")) return require(path.join(lib, name));
  if (!cache[name]) {
    const mod = (cache[name] = { exports: {} });
    const code = ts.transpileModule(fs.readFileSync(path.join(lib, name + ".ts"), "utf8"), {
      compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, esModuleInterop: true },
    }).outputText;
    new Function("require", "module", "exports", code)((id) => load(id.replace("./", "")), mod, mod.exports);
  }
  return cache[name].exports;
}
const { DEMO_SCENARIOS, nextDemoMessages } = load("demo-scenarios");
const { needsCrisisSupport } = load("safety");
const { routeConversation } = load("conversation-engine");

assert.ok(DEMO_SCENARIOS.length >= 8, "The demo needs several topics");
assert.equal(new Set(DEMO_SCENARIOS.map((s) => s.id)).size, DEMO_SCENARIOS.length);
let turns = 0;
for (const scenario of DEMO_SCENARIOS) {
  assert.ok(scenario.messages.length >= 5 && scenario.messages.length <= 10, `${scenario.id}: 5 to 10 messages`);
  assert.equal(new Set(scenario.messages).size, scenario.messages.length);
  // Follow every way of tapping the first or the second suggestion.
  for (let path_ = 0; path_ < 2 ** (scenario.messages.length - 1); path_++) {
    const history = [], sent = [];
    let last, text = scenario.messages[0], step = 0;
    while (text) {
      const crisis = needsCrisisSupport(text);
      if (scenario.id !== "safety") assert.equal(crisis, false, `Unexpected crisis reply: ${text}`);
      else if (!step) assert.equal(crisis, true, "The safety demo must start with a crisis reply");
      const reply = crisis ? "crisis" : routeConversation(text, history.slice(-8), last)?.response ?? `model:${text}`;
      assert.notEqual(reply, last, `${scenario.id}: repeated reply for ${text}`);
      history.push({ role: "user", content: text }, { role: "assistant", content: reply });
      sent.push(text); last = reply; turns++;
      const choices = nextDemoMessages(scenario.id, sent);
      text = choices.length ? choices[Math.min((path_ >> step) & 1, choices.length - 1)] : null;
      step++;
    }
    assert.equal(sent.length, scenario.messages.length, `${scenario.id}: every message can be reached`);
    assert.equal(sent[sent.length - 1], scenario.messages[scenario.messages.length - 1], "Closing message comes last");
  }
}
assert.deepEqual(nextDemoMessages(null, []), []);
console.log(`Demo conversations PASSED: ${DEMO_SCENARIOS.length} topics, ${turns} turns over all tap orders.`);
