"""Training curves, confusion matrix and comparison table from executed training reports."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LABELS = ["Anxiety", "Depression", "Normal", "Suicidal"]


def load(path):
    report = json.loads(Path(path).read_text())
    models = report["models"]
    model = models["Transformer"] if isinstance(models, dict) else models[0]
    return report, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs=2, action="append", metavar=("NAME", "REPORT"), required=True)
    parser.add_argument("--selected", required=True, help="Name of the selected run for the confusion matrix")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    rows, runs = [], {}
    for name, path in args.run:
        report, model = load(path)
        runs[name] = (report, model)
        h, cfg = model["training_history"], report["configuration"]
        rows.append({
            "run": name, "train_samples": report["samples"]["train"], "learning_rate": cfg["learning_rate"],
            "max_length": cfg["max_length"], "selected_epoch": cfg["selected_epoch"],
            "final_train_loss": h["loss"][-1], "best_val_loss": min(h["val_loss"]),
            "val_accuracy": model["validation"]["accuracy"], "val_macro_f1": model["validation"]["macro_f1"],
            "test_accuracy": model["holdout"]["accuracy"], "test_macro_f1": model["holdout"]["macro_f1"],
            "test_suicidal_recall": model["holdout"]["per_class"]["Suicidal"]["recall"],
            "test_suicidal_precision": model["holdout"]["per_class"]["Suicidal"]["precision"],
            "training_minutes": report["runtime"]["seconds"] / 60, "parameters": model["parameters"],
        })

    # Curves: one row per run, loss and macro-F1/accuracy
    fig, axes = plt.subplots(len(runs), 2, figsize=(10, 2.8 * len(runs)), squeeze=False)
    for i, (name, (report, model)) in enumerate(runs.items()):
        h = model["training_history"]
        epochs = range(1, len(h["loss"]) + 1)
        a = axes[i][0]
        a.plot(epochs, h["loss"], "o-", label="train loss")
        a.plot(epochs, h["val_loss"], "s-", label="val loss")
        a.set_title(f"{name}: loss"); a.set_xlabel("epoch"); a.set_xticks(list(epochs)); a.legend(); a.grid(alpha=.3)
        b = axes[i][1]
        b.plot(epochs, h["accuracy"], "o-", label="train acc")
        b.plot(epochs, h["val_accuracy"], "s-", label="val acc")
        b.plot(epochs, h["val_macro_f1"], "^-", label="val macro-F1")
        b.set_title(f"{name}: performance"); b.set_xlabel("epoch"); b.set_xticks(list(epochs)); b.legend(); b.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(args.output / "training_curves.png", dpi=150); plt.close(fig)

    # Validation macro-F1 per epoch, all runs together
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for name, (_, model) in runs.items():
        f1 = model["training_history"]["val_macro_f1"]
        ax.plot(range(1, len(f1) + 1), f1, "o-", label=name)
    ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel("epoch"); ax.set_ylabel("validation macro-F1"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(args.output / "val_f1_comparison.png", dpi=150); plt.close(fig)

    # Confusion matrices for selected run
    _, model = runs[args.selected]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, split, title in ((axes[0], "validation", "Validation"), (axes[1], "holdout", "Test")):
        cm = np.array(model[split]["confusion_matrix"])
        norm = cm / cm.sum(1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for r in range(4):
            for c in range(4):
                ax.text(c, r, f"{cm[r, c]}\n{norm[r, c]:.0%}", ha="center", va="center",
                        color="white" if norm[r, c] > .5 else "black", fontsize=8)
        ax.set_xticks(range(4), LABELS, rotation=30); ax.set_yticks(range(4), LABELS)
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{title} ({args.selected})")
    fig.tight_layout(); fig.savefig(args.output / "confusion_matrix.png", dpi=150); plt.close(fig)

    (args.output / "comparison.json").write_text(json.dumps(rows, indent=2) + "\n")
    for r in rows:
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))


if __name__ == "__main__":
    main()
