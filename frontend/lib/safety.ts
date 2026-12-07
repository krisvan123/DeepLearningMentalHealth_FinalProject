/**
 * Independent crisis-cue detection that runs before every other chat rule.
 *
 * The rules are shared with the FastAPI backend (utils/safety.py) through
 * safety-patterns.json. This is a conservative heuristic for routing people to
 * support resources, not clinical screening; it errs toward offering help.
 */
import rules from "./safety-patterns.json";

const benign = rules.benign.map((source) => new RegExp(source, "g"));
const patterns = rules.patterns.map((source) => new RegExp(source));

/** Lowercase, unify apostrophes and collapse whitespace (mirrors utils/safety.py). */
export function normalizeForSafety(message: string): string {
  return message.toLowerCase().replace(/[‘’ʼ`´]/g, "'").replace(/\s+/g, " ").trim();
}

export function needsCrisisSupport(message: string): boolean {
  if (typeof message !== "string" || !message.trim()) return false;
  let text = normalizeForSafety(message);
  for (const rule of benign) text = text.replace(rule, " ");
  return patterns.some((rule) => rule.test(text));
}
