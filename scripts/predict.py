"""Print the deployed model's class probabilities for one or more texts.

Example:
    python -m scripts.predict "I can't stop worrying about my exams." --output research/analysis/examples.json
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("texts", nargs="+")
    parser.add_argument("--model", type=Path, default=BASE / "models/transformer")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).eval()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    threshold = getattr(model.config, "mindcare_threshold", 0.55)
    max_length = getattr(model.config, "mindcare_max_length", 128)
    temperature = getattr(model.config, "mindcare_temperature", 1.0)
    results = []
    with torch.inference_mode():
        for text in args.texts:
            probs = torch.softmax(model(**tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)).logits / temperature, -1)[0]
            scores = {label: round(float(p), 4) for label, p in zip(labels, probs)}
            top = max(scores, key=scores.get)
            results.append({"text": text, "prediction": top if scores[top] >= threshold else "uncertain", "scores": scores})
    print(json.dumps(results, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
