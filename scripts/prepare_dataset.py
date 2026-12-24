"""Download pinned research data and create disjoint train/validation/test splits.

The published test file takes every Normal and Suicidal text from one Reddit collection
(r/teenagers and r/SuicideWatch) that supplies only 12% and 19% of those classes in the
training file; scripts/check_sources.py measures this. Extra training and validation posts
are therefore drawn from that collection, never from the test file.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
LABELS = ["Anxiety", "Depression", "Normal", "Suicidal"]
DATASET = "ourafla/Mental-Health_Text-Classification_Dataset"
REVISION = "e47ef4f68a0d28d9f174cb8af2323400b14f1a73"
FILES = {"train": "mental_heath_unbanlanced.csv", "test": "mental_health_combined_test.csv"}
CHECKSUMS = {"train": "d41cdc3ec3b8dde8f5553accaccd1a01a59c1440d83d7af6856fab77605c9471",
             "test": "2806f9518b92915b11ea35b16955ac3826fb5d981fc5f9152ee2282f7cffa418"}

REDDIT_DATASET = "joshyii/suicide_depression_detection"
REDDIT_REVISION = "7f52ca0cf88c72add8021661f21e062e0897767a"
REDDIT_FILE = "SuicideAndDepression_Detection.csv"
REDDIT_CHECKSUM = "e6f5354e23f26a6e78ac5f9e48513f15399626c420829703358761a7b96d9a36"
REDDIT_LABELS = {"teenagers": "Normal", "depression": "Depression", "SuicideWatch": "Suicidal"}
SHARED_WORDS = 12


def normalized_key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def download(url, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=90) as response, temporary.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_source(path):
    rows, dropped = [], 0
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"text", "status"}.issubset(reader.fieldnames or []):
            raise ValueError("Source CSV must contain text and status columns")
        for row in reader:
            text, label = (row["text"] or "").strip(), (row["status"] or "").strip()
            if not text or not label:
                dropped += 1
                continue
            if label not in LABELS:
                raise ValueError(f"Unexpected source label: {label!r}")
            rows.append({"text": text, "label": label})
    return rows, dropped


def clean_splits(train_rows, test_rows, seed=42, validation_fraction=0.15):
    """Remove conflicts everywhere. Preserve published test, exclude train overlap.

    Exact normalized matching does not establish author/near-duplicate isolation.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    labels_by_key = defaultdict(set)
    for row in train_rows + test_rows:
        labels_by_key[normalized_key(row["text"])].add(row["label"])
    conflicts = {key for key, labels in labels_by_key.items() if len(labels) > 1}
    seen, test, train = set(conflicts), [], []
    removed = {"conflicting_texts": len(conflicts), "duplicate_or_conflicting_test_rows": 0,
               "duplicate_overlapping_or_conflicting_train_rows": 0}
    for name, rows, output in [("test", test_rows, test), ("train", train_rows, train)]:
        for row in rows:
            key = normalized_key(row["text"])
            if key in seen:
                field = "duplicate_or_conflicting_test_rows" if name == "test" else "duplicate_overlapping_or_conflicting_train_rows"
                removed[field] += 1
                continue
            seen.add(key)
            output.append(row)
    rng, final_train, validation = random.Random(seed), [], []
    for label in LABELS:
        pool = [row for row in train if row["label"] == label]
        if len(pool) < 10 or not any(row["label"] == label for row in test):
            raise ValueError(f"Insufficient independent samples for {label}")
        rng.shuffle(pool)
        n = max(1, round(len(pool) * validation_fraction))
        validation.extend(pool[:n])
        final_train.extend(pool[n:])
    for rows in (final_train, validation, test):
        rng.shuffle(rows)
    return {"train": final_train, "validation": validation, "test": test}, removed


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def letters_key(text):
    """Ignore case, spacing and punctuation: the collections store the same post differently."""
    return "".join(words(text))


def word_runs(text, size=SHARED_WORDS):
    tokens = words(text)
    return {" ".join(tokens[i:i + size]) for i in range(max(1, len(tokens) - size + 1))}


def read_reddit(path):
    csv.field_size_limit(10 ** 9)
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            label, text = REDDIT_LABELS.get(row.get("class")), (row.get("text") or "").strip()
            if label and text:
                yield {"text": text, "label": label}


def add_reddit(splits, rows, per_class, seed=42, validation_fraction=0.15):
    """Add per_class posts per subreddit label to train/validation. The test split is untouched.

    A post is skipped if it already exists in any split, appears under two labels, or shares
    a run of twelve words with any test or validation text.
    """
    known = {letters_key(row["text"]) for split in splits.values() for row in split}
    reserved = set().union(*(word_runs(row["text"]) for name in ("test", "validation") for row in splits[name]))
    pools, labels = defaultdict(dict), defaultdict(set)
    for row in rows:
        key = letters_key(row["text"])
        labels[key].add(row["label"])
        pools[row["label"]].setdefault(key, row)
    rng, stats = random.Random(seed), {"already_in_dataset": 0, "conflicting": 0, "shares_text_with_test_or_validation": 0}
    result = {name: list(split) for name, split in splits.items()}
    for label in sorted(pools):
        keys, chosen = sorted(pools[label]), []
        rng.shuffle(keys)
        for key in keys:
            if len(chosen) == per_class:
                break
            row = pools[label][key]
            if not key or key in known:
                stats["already_in_dataset"] += 1
            elif len(labels[key]) > 1:
                stats["conflicting"] += 1
            elif word_runs(row["text"]) & reserved:
                stats["shares_text_with_test_or_validation"] += 1
            else:
                chosen.append(row)
        if len(chosen) < per_class:
            raise ValueError(f"Only {len(chosen)} new {label} posts are available")
        n = round(per_class * validation_fraction)
        result["validation"].extend(chosen[:n])
        result["train"].extend(chosen[n:])
    for name in ("train", "validation"):
        rng.shuffle(result[name])
    return result, stats


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BASE / "data/mental_health")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reddit-per-class", type=int, default=6000,
                        help="Extra posts per class for Normal, Depression and Suicidal; 0 rebuilds the first version of the data")
    args = parser.parse_args()
    inputs, sources, empty = {}, {}, {}
    for split, filename in FILES.items():
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{filename}"
        path = args.output / "raw" / filename
        if not path.is_file() or sha256(path) != CHECKSUMS[split]:
            download(url, path)
        if sha256(path) != CHECKSUMS[split]:
            raise ValueError(f"Downloaded {split} file does not match the verified source checksum")
        inputs[split], empty[split] = read_source(path)
        sources[split] = {"url": url, "sha256": sha256(path), "rows": len(inputs[split])}
    splits, removed = clean_splits(inputs["train"], inputs["test"], args.seed)
    supplement = None
    if args.reddit_per_class:
        url = f"https://huggingface.co/datasets/{REDDIT_DATASET}/resolve/{REDDIT_REVISION}/{REDDIT_FILE}"
        path = args.output / "raw" / REDDIT_FILE
        if not path.is_file() or sha256(path) != REDDIT_CHECKSUM:
            download(url, path)
        if sha256(path) != REDDIT_CHECKSUM:
            raise ValueError("Downloaded Reddit file does not match the verified source checksum")
        splits, skipped = add_reddit(splits, read_reddit(path), args.reddit_per_class, args.seed)
        supplement = {"dataset": REDDIT_DATASET, "revision": REDDIT_REVISION, "url": url, "sha256": REDDIT_CHECKSUM,
                      "label_map": REDDIT_LABELS, "per_class": args.reddit_per_class, "skipped": skipped}
    hashes = {}
    for split, rows in splits.items():
        path = args.output / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        hashes[split] = sha256(path)
    report = {"dataset": DATASET, "revision": REVISION, "seed": args.seed,
              "language": "en", "class_labels": LABELS, "sources": sources,
              "split_sha256": hashes, "dropped_empty": empty, "removed": removed, "supplement": supplement,
              "samples": {name: len(rows) for name, rows in splits.items()},
              "per_class": {name: dict(Counter(row["label"] for row in rows)) for name, rows in splits.items()},
              "limitations": "Exact normalized deduplication only; no author/group IDs. Near-duplicate and cross-domain generalization remain unverified."}
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
