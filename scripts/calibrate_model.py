"""Calibrate a checkpoint's probabilities on the validation split (temperature scaling).

One number T > 0 divides the logits before softmax. It never changes the predicted class,
only how confident the model sounds. T minimises the validation loss; half of the validation
split fits T and the other half checks it. The test split is not used here.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from scripts.evaluate_model import score
from scripts.prepare_dataset import LABELS

BASE = Path(__file__).resolve().parents[1]


def softmax(logits):
    exps = np.exp(logits - logits.max(1, keepdims=True))
    return exps / exps.sum(1, keepdims=True)


def loss(logits, truth):
    return float(-np.log(np.clip(softmax(logits)[np.arange(len(truth)), truth], 1e-12, 1)).mean())


def calibration_error(logits, truth, bins=15):
    """Average gap between confidence and accuracy, weighted by the number of texts per bin."""
    probabilities = softmax(logits)
    confidence, correct = probabilities.max(1), probabilities.argmax(1) == truth
    group = np.minimum((confidence * bins).astype(int), bins - 1)
    return float(sum(abs(confidence[group == b].mean() - correct[group == b].mean()) * (group == b).mean()
                     for b in range(bins) if (group == b).any()))


def fit_temperature(logits, truth):
    return float(minimize_scalar(lambda t: loss(logits / t, truth), bounds=(0.25, 5), method="bounded").x)


def answered(logits, truth, threshold):
    probabilities = softmax(logits)
    keep = probabilities.max(1) >= threshold
    correct = probabilities.argmax(1) == truth
    return {"threshold": threshold, "share_answered": float(keep.mean()),
            "accuracy_on_answered": float(correct[keep].mean()) if keep.any() else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=BASE / "data/mental_health")
    parser.add_argument("--output", type=Path, default=BASE / "research/analysis/calibration.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=None, help="Store the temperature and this threshold in the checkpoint's config.json")
    args = parser.parse_args()
    rows = [json.loads(line) for line in (args.data / "validation.jsonl").read_text(encoding="utf-8").split("\n") if line]
    logits, _ = score(args.model, rows)
    truth = np.array([LABELS.index(row["label"]) for row in rows])
    order = np.random.default_rng(args.seed).permutation(len(rows))
    fit, check = order[:len(rows) // 2], order[len(rows) // 2:]
    temperature = fit_temperature(logits[fit], truth[fit])
    result = {"model": args.model.name, "split": "validation", "temperature": temperature,
              "fit_examples": len(fit), "check_examples": len(check),
              "check_before": {"loss": loss(logits[check], truth[check]), "calibration_error": calibration_error(logits[check], truth[check])},
              "check_after": {"loss": loss(logits[check] / temperature, truth[check]),
                              "calibration_error": calibration_error(logits[check] / temperature, truth[check])},
              "thresholds_after": [answered(logits[check] / temperature, truth[check], t / 100) for t in range(40, 95, 5)]}
    if args.threshold:
        config = json.loads((args.model / "config.json").read_text())
        config.update(mindcare_temperature=round(temperature, 4), mindcare_threshold=args.threshold)
        (args.model / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        result["stored"] = {"temperature": round(temperature, 4), "threshold": args.threshold}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
