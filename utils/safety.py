"""Independent conservative safety cues for a research prototype.

The rules live in ``frontend/lib/safety-patterns.json`` so the browser and this
backend always share one definition. This heuristic is not clinical screening
and cannot detect every concerning message; it errs toward offering support.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

PATTERNS_PATH = Path(__file__).resolve().parents[1] / "frontend" / "lib" / "safety-patterns.json"
_APOSTROPHES = re.compile(r"[‘’ʼ`´]")
_SPACES = re.compile(r"\s+")


@lru_cache(maxsize=1)
def _rules():
    data = json.loads(PATTERNS_PATH.read_text(encoding="utf-8"))
    return ([re.compile(p) for p in data["benign"]], [re.compile(p) for p in data["patterns"]])


def normalize_for_safety(message: str) -> str:
    """Lowercase, unify apostrophes and collapse whitespace (mirrors lib/safety.ts)."""
    return _SPACES.sub(" ", _APOSTROPHES.sub("'", message.lower())).strip()


def needs_crisis_support(message: str) -> bool:
    """Detect explicit English/Indonesian crisis cues, not a diagnosis."""
    if not isinstance(message, str) or not message.strip():
        return False
    benign, patterns = _rules()
    text = normalize_for_safety(message)
    for rule in benign:
        text = rule.sub(" ", text)
    return any(rule.search(text) for rule in patterns)
