"""Comparison models on the same splits as the Transformer: TF-IDF + Logistic Regression and a Bi-LSTM.

Both are selected on validation macro-F1 only; the test split is evaluated once at the end.
Results go to research/results/baseline-<name>.json in the same format as the Transformer runs.
"""
import argparse
import importlib.metadata
import json
import pickle
import random
import re
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch import nn

from scripts.prepare_dataset import LABELS
from scripts.train_transformer import read_splits

BASE = Path(__file__).resolve().parents[1]
TOKEN = re.compile(r"[a-z0-9']+")
SAMPLE = "I can't stop worrying about everything and I barely sleep anymore."


def metrics(truth, predictions, loss=None):
    report = classification_report(truth, predictions, labels=list(range(len(LABELS))),
                                   target_names=LABELS, output_dict=True, zero_division=0)
    out = {"accuracy": float(accuracy_score(truth, predictions)),
           "macro_f1": float(report["macro avg"]["f1-score"]),
           "confusion_matrix": confusion_matrix(truth, predictions, labels=list(range(len(LABELS)))).tolist(),
           "per_class": {label: report[label] for label in LABELS}}
    if loss is not None:
        out["loss"] = loss
    return out


def latency_ms(predict_one, runs=200):
    for _ in range(10):
        predict_one(SAMPLE)
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        predict_one(SAMPLE)
        times.append((time.perf_counter() - start) * 1000)
    return {"median": statistics.median(times), "p95": float(np.percentile(times, 95))}


def evidence(name, splits, provenance, configuration, started, model_info, cost, threads):
    return {
        "schema_version": 2, "generated_at": datetime.now(timezone.utc).isoformat(),
        "class_labels": LABELS, "architecture": name, "language": "en", "base_model": None,
        "samples": {split: len(rows) for split, rows in splits.items()},
        "per_class_counts": {split: dict(Counter(row["label"] for row in rows)) for split, rows in splits.items()},
        "dataset": provenance, "configuration": configuration,
        "runtime": {"device": "cpu", "threads": threads, "seconds": time.monotonic() - started,
                    "packages": {n: importlib.metadata.version(n) for n in ("torch", "scikit-learn", "numpy")}},
        "models": {name: model_info}, "cost": cost,
        "limitations": ["Same splits and selection rule as the Transformer runs; single seed."],
    }


# ---------------------------------------------------------------- TF-IDF + Logistic Regression
def run_tfidf(splits, provenance, args, out_dir):
    started = time.monotonic()
    texts = {s: [r["text"] for r in rows] for s, rows in splits.items()}
    labels = {s: np.array([LABELS.index(r["label"]) for r in rows]) for s, rows in splits.items()}
    vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True)
    x_train = vectorizer.fit_transform(texts["train"])
    x_val, x_test = vectorizer.transform(texts["validation"]), vectorizer.transform(texts["test"])
    history, best = {"C": [], "val_accuracy": [], "val_macro_f1": []}, None
    for c in (0.5, 1.0, 2.0, 4.0, 8.0):
        clf = LogisticRegression(C=c, max_iter=2000, random_state=args.seed).fit(x_train, labels["train"])
        val = metrics(labels["validation"], clf.predict(x_val))
        history["C"].append(c)
        history["val_accuracy"].append(val["accuracy"])
        history["val_macro_f1"].append(val["macro_f1"])
        print(json.dumps({"model": "tfidf-lr", "C": c, "val_macro_f1": val["macro_f1"]}), flush=True)
        if best is None or val["macro_f1"] > best[1]["macro_f1"]:
            best = (clf, val, c)
    clf, validation, c = best
    holdout = metrics(labels["test"], clf.predict(x_test))
    path = out_dir / "tfidf-lr.pkl"
    path.write_bytes(pickle.dumps((vectorizer, clf)))
    cost = {"latency_ms": latency_ms(lambda t: clf.predict_proba(vectorizer.transform([t]))),
            "model_mb": path.stat().st_size / 1e6}
    info = {"parameters": int(clf.coef_.size + clf.intercept_.size), "validation": validation,
            "holdout": holdout, "training_history": history}
    config = {"seed": args.seed, "features": "word 1-2 gram TF-IDF, min_df 2, max 200k, sublinear tf",
              "vocabulary": len(vectorizer.vocabulary_), "selected_C": c,
              "selection_metric": "validation_macro_f1"}
    return evidence("TF-IDF + Logistic Regression", splits, provenance, config, started, info, cost, args.threads)


# ---------------------------------------------------------------- Bi-LSTM
def tokenize(text):
    return TOKEN.findall(text.lower())


class BiLSTM(nn.Module):
    def __init__(self, vocab_size, embed=128, hidden=128, classes=4, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed, padding_idx=0)
        self.lstm = nn.LSTM(embed, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, classes)

    def forward(self, ids, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(self.embedding(ids), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return self.head(self.dropout(torch.cat([hidden[-2], hidden[-1]], dim=1)))


def encode(rows, vocab, max_length):
    ids = [[vocab.get(t, 1) for t in tokenize(r["text"])][:max_length] or [1] for r in rows]
    return ids, [LABELS.index(r["label"]) for r in rows]


def batches(ids, labels, batch_size, shuffle, generator=None):
    order = torch.randperm(len(ids), generator=generator).tolist() if shuffle else list(range(len(ids)))
    for start in range(0, len(order), batch_size):
        chunk = order[start:start + batch_size]
        lengths = torch.tensor([len(ids[i]) for i in chunk])
        padded = torch.zeros(len(chunk), int(lengths.max()), dtype=torch.long)
        for row, i in enumerate(chunk):
            padded[row, :len(ids[i])] = torch.tensor(ids[i])
        yield padded, lengths, torch.tensor([labels[i] for i in chunk])


def lstm_eval(model, ids, labels, batch_size):
    model.eval()
    truth, predictions, total = [], [], 0.0
    with torch.inference_mode():
        for x, lengths, y in batches(ids, labels, batch_size, False):
            logits = model(x, lengths)
            total += nn.functional.cross_entropy(logits, y, reduction="sum").item()
            truth.extend(y.tolist())
            predictions.extend(logits.argmax(-1).tolist())
    return metrics(truth, predictions, total / len(truth))


def run_bilstm(splits, provenance, args, out_dir):
    started = time.monotonic()
    counts = Counter(t for r in splits["train"] for t in tokenize(r["text"]))
    vocab = {"<pad>": 0, "<unk>": 1}
    for token, n in counts.most_common(args.lstm_vocab):
        if n < 2:
            break
        vocab[token] = len(vocab)
    data = {s: encode(rows, vocab, args.max_length) for s, rows in splits.items()}
    model = BiLSTM(len(vocab))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lstm_lr)
    generator = torch.Generator().manual_seed(args.seed)
    history = {k: [] for k in ("loss", "accuracy", "val_loss", "val_accuracy", "val_macro_f1")}
    best_f1, best_epoch, weights = -1.0, 0, out_dir / "bilstm.pt"
    for epoch in range(args.lstm_epochs):
        model.train()
        total, correct, count = 0.0, 0, 0
        for x, lengths, y in batches(*data["train"], args.batch_size, True, generator):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, lengths)
            loss = nn.functional.cross_entropy(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(y)
            correct += int((logits.argmax(-1) == y).sum())
            count += len(y)
        val = lstm_eval(model, *data["validation"], args.batch_size)
        for k, v in {"loss": total / count, "accuracy": correct / count, "val_loss": val["loss"],
                     "val_accuracy": val["accuracy"], "val_macro_f1": val["macro_f1"]}.items():
            history[k].append(v)
        print(json.dumps({"model": "bilstm", "epoch": epoch + 1, "val_macro_f1": val["macro_f1"]}), flush=True)
        if val["macro_f1"] > best_f1:
            best_f1, best_epoch = val["macro_f1"], epoch + 1
            torch.save(model.state_dict(), weights)
    model.load_state_dict(torch.load(weights, weights_only=True))
    validation = lstm_eval(model, *data["validation"], args.batch_size)
    holdout = lstm_eval(model, *data["test"], args.batch_size)
    (out_dir / "bilstm_vocab.json").write_text(json.dumps(vocab))
    model.eval()

    def predict_one(text):
        ids, _ = encode([{"text": text, "label": LABELS[0]}], vocab, args.max_length)
        with torch.inference_mode():
            return model(torch.tensor(ids), torch.tensor([len(ids[0])]))

    cost = {"latency_ms": latency_ms(predict_one), "model_mb": weights.stat().st_size / 1e6}
    info = {"parameters": sum(p.numel() for p in model.parameters()), "validation": validation,
            "holdout": holdout, "training_history": history}
    config = {"seed": args.seed, "epochs": args.lstm_epochs, "batch_size": args.batch_size,
              "max_length": args.max_length, "learning_rate": args.lstm_lr, "optimizer": "Adam",
              "vocabulary": len(vocab), "embedding_dim": 128, "lstm_hidden": 128, "dropout": 0.3,
              "pretrained": False, "selected_epoch": best_epoch, "selection_metric": "validation_macro_f1"}
    return evidence("Bi-LSTM", splits, provenance, config, started, info, cost, args.threads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE / "data/mental_health")
    parser.add_argument("--output", type=Path, default=BASE / "models/baselines")
    parser.add_argument("--suffix", default="", help="Added to the result file name, e.g. -reddit")
    parser.add_argument("--only", choices=("tfidf", "bilstm"), default=None)
    parser.add_argument("--max-length", type=int, default=128, help="Bi-LSTM word tokens, same budget as the Transformer")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lstm-epochs", type=int, default=6)
    parser.add_argument("--lstm-lr", type=float, default=1e-3)
    parser.add_argument("--lstm-vocab", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=True)
    splits, provenance = read_splits(args.data)
    results = BASE / "research/results"
    results.mkdir(parents=True, exist_ok=True)
    for name, run in (("tfidf", run_tfidf), ("bilstm", run_bilstm)):
        if args.only and args.only != name:
            continue
        report = run(splits, provenance, args, args.output)
        target = results / f"baseline-{'tfidf-lr' if name == 'tfidf' else 'bilstm'}{args.suffix}.json"
        target.write_text(json.dumps(report, indent=2) + "\n")
        model = next(iter(report["models"].values()))
        print(json.dumps({"saved": str(target.relative_to(BASE)), "val_macro_f1": model["validation"]["macro_f1"],
                          "test_macro_f1": model["holdout"]["macro_f1"], "seconds": report["runtime"]["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
