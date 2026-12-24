"""How certain are test differences between checkpoints? Paired bootstrap over the test texts.

Example:
    python -m scripts.bootstrap_test E5=models/exp-e5-minilm E7=models/transformer
The intervals cover the choice of test texts only. They do not cover different training seeds.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from scripts.evaluate_model import score
from scripts.prepare_dataset import LABELS

BASE = Path(__file__).resolve().parents[1]


def macro_f1(truth, predicted):
    return float(f1_score(truth, predicted, average="macro"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+", metavar="NAME=FOLDER")
    parser.add_argument("--data", type=Path, default=BASE / "data/mental_health")
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=BASE / "research/analysis/bootstrap_test.json")
    args = parser.parse_args()
    rows = [json.loads(line) for line in (args.data / "test.jsonl").read_text(encoding="utf-8").split("\n") if line]
    truth = np.array([LABELS.index(row["label"]) for row in rows])
    words = np.array([len(row["text"].split()) for row in rows])
    long_normal = (truth == LABELS.index("Normal")) & (words > 60)
    predictions = {}
    for item in args.models:
        name, folder = item.split("=", 1)
        predictions[name] = score(Path(folder), rows)[0].argmax(1)
    rng, differences = np.random.default_rng(args.seed), {}
    draws = [rng.integers(0, len(truth), len(truth)) for _ in range(args.samples)]
    for older, newer in itertools.combinations(predictions, 2):
        values = [macro_f1(truth[i], predictions[newer][i]) - macro_f1(truth[i], predictions[older][i]) for i in draws]
        differences[f"{newer} minus {older}"] = {
            "difference": macro_f1(truth, predictions[newer]) - macro_f1(truth, predictions[older]),
            "interval_95": [float(v) for v in np.percentile(values, [2.5, 97.5])]}
    result = {"samples": args.samples, "seed": args.seed, "test_macro_f1": {n: macro_f1(truth, p) for n, p in predictions.items()},
              "recall_normal_over_60_words": {n: float((p[long_normal] == LABELS.index("Normal")).mean()) for n, p in predictions.items()},
              "differences": differences}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
