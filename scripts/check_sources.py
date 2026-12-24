"""Measure where each split's texts come from, and how close test texts are to training texts.

Compares every split with the Reddit collection used in prepare_dataset (r/teenagers,
r/SuicideWatch, r/depression). Writes shares only, never post text.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from scripts.prepare_dataset import CHECKSUMS, FILES, LABELS, REDDIT_FILE, clean_splits, letters_key, read_reddit, read_source, sha256, word_runs

BASE = Path(__file__).resolve().parents[1]


def shares(splits, collection):
    out = {}
    for name, rows in splits.items():
        out[name] = {}
        for label in LABELS:
            texts = [row["text"] for row in rows if row["label"] == label]
            found = sum(letters_key(text) in collection[label] for text in texts)
            out[name][label] = {"texts": len(texts), "from_reddit_collection": found, "share": found / len(texts)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE / "data/mental_health")
    parser.add_argument("--output", type=Path, default=BASE / "research/analysis/source_mixture.json")
    args = parser.parse_args()
    raw = args.data / "raw"
    for split, name in FILES.items():
        if sha256(raw / name) != CHECKSUMS[split]:
            raise ValueError("Run python -m scripts.prepare_dataset first")
    collection = defaultdict(set)
    for row in read_reddit(raw / REDDIT_FILE):
        collection[row["label"]].add(letters_key(row["text"]))
    published, _ = clean_splits(read_source(raw / FILES["train"])[0], read_source(raw / FILES["test"])[0])
    current = {name: [json.loads(line) for line in (args.data / f"{name}.jsonl").read_text(encoding="utf-8").split("\n") if line]
               for name in ("train", "validation", "test")}
    train_runs = set()
    for row in current["train"]:
        train_runs |= {hash(run) for run in word_runs(row["text"])}
    overlap = sum(any(hash(run) in train_runs for run in word_runs(row["text"])) for row in current["test"])
    result = {"before_supplement": shares(published, collection), "after_supplement": shares(current, collection),
              "test_texts_sharing_12_words_with_train": {"count": overlap, "share": overlap / len(current["test"])}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for stage in ("before_supplement", "after_supplement"):
        for name, labels in result[stage].items():
            print(stage, name, {label: round(value["share"], 3) for label, value in labels.items()})
    print(result["test_texts_sharing_12_words_with_train"])


if __name__ == "__main__":
    main()
