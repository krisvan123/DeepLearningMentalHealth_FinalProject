"""Error analysis and computational cost for a trained checkpoint.

Writes predictions by test index (no raw text, matching the repository's
no-republication policy), error patterns, abstention effect and cost figures.
"""
import argparse
import json
import os
import resource
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from scripts.prepare_dataset import LABELS

BASE = Path(__file__).resolve().parents[1]


def predict(model, tokenizer, texts, max_length, batch_size=64):
    probs = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            enc = tokenizer(texts[start:start + batch_size], truncation=True, max_length=max_length,
                            padding=True, return_tensors="pt")
            probs.append(torch.softmax(model(**enc).logits / getattr(model.config, "mindcare_temperature", 1.0), -1).numpy())
    return np.concatenate(probs)


def length_bucket(n_tokens, max_length):
    if n_tokens <= 32:
        return "<=32"
    if n_tokens <= 64:
        return "33-64"
    if n_tokens <= max_length:
        return f"65-{max_length}"
    return f">{max_length} (truncated)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=BASE / "models/transformer")
    parser.add_argument("--data", type=Path, default=BASE / "data/mental_health")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=None, help="Default: the threshold stored with the checkpoint")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--latency-runs", type=int, default=200)
    args = parser.parse_args()
    args.model = args.model.resolve()
    torch.set_num_threads(args.threads)

    report = json.loads((args.model / "training_report.json").read_text())
    max_length = report["configuration"]["max_length"]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    model = AutoModelForSequenceClassification.from_pretrained(args.model).float().eval()
    args.threshold = args.threshold or getattr(model.config, "mindcare_threshold", 0.55)

    rows = [json.loads(line) for line in (args.data / "test.jsonl").read_text().split("\n") if line]
    texts = [r["text"] for r in rows]
    truth = np.array([LABELS.index(r["label"]) for r in rows])

    start = time.perf_counter()
    probs = predict(model, tokenizer, texts, max_length)
    batch_seconds = time.perf_counter() - start
    pred = probs.argmax(1)
    conf = probs.max(1)
    correct = pred == truth
    n_tokens = [len(tokenizer(t, truncation=False)["input_ids"]) for t in texts]

    # Confusion pairs
    pairs = Counter((LABELS[t], LABELS[p]) for t, p in zip(truth, pred) if t != p)
    # Length buckets
    buckets = {}
    for b, ok in zip((length_bucket(n, max_length) for n in n_tokens), correct):
        d = buckets.setdefault(b, {"n": 0, "correct": 0})
        d["n"] += 1
        d["correct"] += int(ok)
    for d in buckets.values():
        d["accuracy"] = d["correct"] / d["n"]
    # Recall per class by word count (exposes the length shortcut on Normal)
    word_buckets = (("<=20 words", 0, 20), ("21-60 words", 21, 60), (">60 words", 61, 10**9))
    recall_by_words = {}
    for label_index, label in enumerate(LABELS):
        recall_by_words[label] = {}
        for name, low, high in word_buckets:
            idx = [i for i, r in enumerate(rows) if truth[i] == label_index and low <= len(r["text"].split()) <= high]
            recall_by_words[label][name] = {"n": len(idx), "recall": float(np.mean([pred[i] == truth[i] for i in idx])) if idx else None}
    # Confidence
    conf_stats = {"mean_confidence_correct": float(conf[correct].mean()),
                  "mean_confidence_wrong": float(conf[~correct].mean())}
    keep = conf >= args.threshold
    abstention = {"threshold": args.threshold, "coverage": float(keep.mean()),
                  "accuracy_on_answered": float(correct[keep].mean()),
                  "abstained": int((~keep).sum()),
                  "wrong_among_abstained": int((~correct[~keep]).sum())}
    # Confident errors (indices only)
    wrong_idx = np.where(~correct)[0]
    confident_errors = sorted(wrong_idx, key=lambda i: -conf[i])[:15]

    # Latency: single message
    sample = "I can't stop worrying about everything and I barely sleep anymore."
    with torch.inference_mode():
        for _ in range(10):
            model(**tokenizer(sample, return_tensors="pt"))
        times = []
        for _ in range(args.latency_runs):
            t0 = time.perf_counter()
            model(**tokenizer(sample, return_tensors="pt", truncation=True, max_length=max_length))
            times.append((time.perf_counter() - t0) * 1000)
    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    weights = args.model / "model.safetensors"
    onnx = BASE / "frontend/public/models/mindcare-minilm/onnx/model_quantized.onnx"
    out = {
        "checkpoint": str(args.model.relative_to(BASE)),
        "test_size": len(rows),
        "accuracy": float(correct.mean()),
        "confusion_pairs": [{"true": a, "predicted": b, "count": c} for (a, b), c in pairs.most_common()],
        "accuracy_by_token_length": buckets,
        "recall_by_word_count": recall_by_words,
        "share_truncated": float(np.mean([n > max_length for n in n_tokens])),
        "confidence": conf_stats,
        "abstention": abstention,
        "most_confident_errors": [{"test_index": int(i), "true": LABELS[truth[i]], "predicted": LABELS[pred[i]],
                                   "confidence": float(conf[i]), "tokens": n_tokens[i]} for i in confident_errors],
        "predictions": [{"label": LABELS[p], "confidence": round(float(c), 4)} for p, c in zip(pred, conf)],
        "cost": {
            "parameters": sum(p.numel() for p in model.parameters()),
            "weights_mb": weights.stat().st_size / 1e6,
            "onnx_mb": onnx.stat().st_size / 1e6 if onnx.exists() and args.model.name == "transformer" else None,
            "single_message_latency_ms": {"median": statistics.median(times),
                                          "p95": float(np.percentile(times, 95))},
            "test_set_batch_seconds": batch_seconds,
            "throughput_texts_per_second": len(rows) / batch_seconds,
            "peak_rss_mb_process": rss_after / 1024,
            "rss_mb_before_model_load": rss_before / 1024,
            "threads": args.threads,
            "device": "cpu",
            "cpu": os.uname().machine,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("accuracy", "confusion_pairs", "accuracy_by_token_length",
                                          "confidence", "abstention", "cost")}, indent=1))


if __name__ == "__main__":
    main()
