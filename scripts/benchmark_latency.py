"""Measure single-message latency of all compared models in one process, on the same machine.

Reads models/transformer (BERT-Tiny) and the comparison models written by scripts/train_baselines.py.
Writes research/analysis/latency.json.
"""
import argparse
import json
import os
import pickle
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from scripts.prepare_dataset import LABELS
from scripts.train_baselines import BiLSTM, SAMPLE, encode

BASE = Path(__file__).resolve().parents[1]


def measure(predict_one, runs):
    for _ in range(20):
        predict_one(SAMPLE)
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        predict_one(SAMPLE)
        times.append((time.perf_counter() - start) * 1000)
    return {"median_ms": statistics.median(times), "p95_ms": float(np.percentile(times, 95))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transformer", type=Path, default=BASE / "models/transformer")
    parser.add_argument("--baselines", type=Path, default=BASE / "models/baselines")
    parser.add_argument("--runs", type=int, default=300)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, default=BASE / "research/analysis/latency.json")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    vectorizer, clf = pickle.loads((args.baselines / "tfidf-lr.pkl").read_bytes())
    vocab = json.loads((args.baselines / "bilstm_vocab.json").read_text())
    bilstm = BiLSTM(len(vocab))
    bilstm.load_state_dict(torch.load(args.baselines / "bilstm.pt", weights_only=True))
    bilstm.eval()
    max_length = json.loads((BASE / "research/results/baseline-bilstm.json").read_text())["configuration"]["max_length"]
    tokenizer = AutoTokenizer.from_pretrained(args.transformer)
    bert = AutoModelForSequenceClassification.from_pretrained(args.transformer).eval()

    def run_bilstm(text):
        ids, _ = encode([{"text": text, "label": LABELS[0]}], vocab, max_length)
        with torch.inference_mode():
            return bilstm(torch.tensor(ids), torch.tensor([len(ids[0])]))

    def run_bert(text):
        with torch.inference_mode():
            return bert(**tokenizer(text, return_tensors="pt", truncation=True, max_length=128))

    results = {
        "TF-IDF + Logistic Regression": measure(lambda t: clf.predict_proba(vectorizer.transform([t])), args.runs),
        "Bi-LSTM": measure(run_bilstm, args.runs),
        "BERT-Tiny": measure(run_bert, args.runs),
    }
    out = {"sample": SAMPLE, "runs": args.runs, "threads": args.threads, "device": "cpu",
           "machine": platform.machine(), "cpu_count": os.cpu_count(), "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
