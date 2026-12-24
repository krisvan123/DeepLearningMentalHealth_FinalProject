"""Score saved checkpoints, or the exact 8-bit file that the website loads, on a data split.

Examples:
    python -m scripts.evaluate_model models/minilm-v1 models/minilm-v2 --split validation
    python -m scripts.evaluate_model frontend/public/models/mindcare-minilm --split test

A folder with onnx/model_quantized.onnx is run with ONNX Runtime, any other folder with PyTorch.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from scripts.prepare_dataset import LABELS, sha256

BASE = Path(__file__).resolve().parents[1]


def load_logits(folder):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    onnx = folder / "onnx/model_quantized.onnx"
    if onnx.is_file():
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(onnx), sess_options=options, providers=["CPUExecutionProvider"])
        return tokenizer, onnx, lambda batch: session.run(None, {k: batch[k] for k in ("input_ids", "attention_mask", "token_type_ids")})[0]
    import torch
    from transformers import AutoModelForSequenceClassification
    torch.set_num_threads(2)
    model = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True).float().eval()

    def run(batch):
        with torch.inference_mode():
            return model(**{k: torch.as_tensor(v) for k, v in batch.items()}).logits.numpy()
    return tokenizer, folder / "model.safetensors", run


def score(folder, rows, batch_size=32):
    tokenizer, weights, run = load_logits(folder)
    max_length = json.loads((folder / "config.json").read_text())["mindcare_max_length"]
    texts = [row["text"].strip() for row in rows]
    order = sorted(range(len(rows)), key=lambda i: len(texts[i]))
    logits = np.zeros((len(rows), len(LABELS)), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        part = order[start:start + batch_size]
        batch = tokenizer([texts[i] for i in part], truncation=True, max_length=max_length, padding=True, return_tensors="np")
        logits[part] = run(dict(batch))
    truth, predicted = [LABELS.index(row["label"]) for row in rows], logits.argmax(1)
    report = classification_report(truth, predicted, labels=range(len(LABELS)), target_names=LABELS, output_dict=True, zero_division=0)
    return logits, {"file": weights.name, "sha256": sha256(weights), "max_length": max_length,
                    "accuracy": float(accuracy_score(truth, predicted)), "macro_f1": float(report["macro avg"]["f1-score"]),
                    "per_class_f1": {label: float(report[label]["f1-score"]) for label in LABELS},
                    "per_class_recall": {label: float(report[label]["recall"]) for label in LABELS},
                    "confusion_matrix": confusion_matrix(truth, predicted, labels=range(len(LABELS))).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--data", type=Path, default=BASE / "data/mental_health")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    path = args.data / f"{args.split}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
    results = {}
    for folder in args.models:
        _, results[folder.name] = score(folder, rows)
        print(folder.name, {k: round(results[folder.name][k], 4) for k in ("accuracy", "macro_f1")}, flush=True)
    out = {"split": args.split, "split_sha256": sha256(path), "examples": len(rows), "models": results}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
