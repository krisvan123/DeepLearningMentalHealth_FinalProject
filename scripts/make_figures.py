"""Presentation and report figures, drawn only from executed results.

Inputs: research/results/*.json (training runs, comparison models) and research/analysis/*.json.
Output: docs/figures/*.png
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
RESULTS, ANALYSIS = BASE / "research/results", BASE / "research/analysis"
LABELS = ["Anxiety", "Depression", "Normal", "Suicidal"]
INK, MUTED, GRID, CARD = "#1A1A1A", "#5C5C5C", "#DCDCD8", "#F4F3F0"
GREEN, RED, LIGHT_GREEN = "#2F6B5F", "#B5452B", "#A9C7BF"


def setup_fonts():
    for path in list(Path("/usr/share/fonts").rglob("Inter*")) + list(Path.home().joinpath(".fonts").glob("Inter*")):
        try:
            font_manager.fontManager.addfont(str(path))
        except (OSError, RuntimeError):
            pass
    names = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({
        "font.family": "Inter" if "Inter" in names else "DejaVu Sans", "font.size": 10,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": CARD, "axes.facecolor": CARD,
        "savefig.facecolor": CARD, "savefig.dpi": 300,
    })


def load(name):
    report = json.loads((RESULTS / f"{name}.json").read_text())
    return report, next(iter(report["models"].values()))


def comma(v, digits=3):
    return f"{v:.{digits}f}".replace(".", ",")


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=10, fontweight="bold", color=MUTED, pad=12)


def hbar(ax, labels, values, highlight, fmt):
    colors = [GREEN if i == highlight else GRID for i in range(len(values))]
    ax.barh(range(len(values)), values, color=colors, height=0.6)
    ax.set_yticks(range(len(values)), labels)
    ax.invert_yaxis()
    for i, v in enumerate(values):
        ax.text(v + max(values) * 0.015, i, fmt(v), va="center", fontsize=10,
                color=GREEN if i == highlight else INK, fontweight="bold" if i == highlight else "normal")
        if i == highlight:
            ax.get_yticklabels()[i].set_color(GREEN)
            ax.get_yticklabels()[i].set_fontweight("bold")
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def class_distribution(out):
    report, _ = load("transformer")
    counts = report["per_class_counts"]["train"]
    order = sorted(LABELS, key=lambda c: -counts[c])
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    title(ax, "Distribusi data latih per kelas")
    hbar(ax, order, [counts[c] for c in order], None, lambda v: f"{v:,}".replace(",", "."))
    ax.set_xlim(0, max(counts.values()) * 1.25)
    fig.tight_layout()
    fig.savefig(out / "class_distribution.png")
    plt.close(fig)


def experiment_f1(out):
    runs = [("B: 8 rb data", "subset_baseline"), ("E1: LR 5e-5", "exp-e1-lr5e-5"), ("E2: LR 2e-5", "exp-lr2e-5"),
            ("E3: LR 1e-4", "exp-lr1e-4"), ("E4: 64 token", "exp-len64"), ("E5: MiniLM", "exp-e5-minilm"),
            ("E6: data Reddit", "exp-e6-tiny-reddit"), ("E7: MiniLM + Reddit", "exp-e7-minilm-reddit")]
    values = [load(name)[1]["holdout"]["macro_f1"] for _, name in runs]
    fig, ax = plt.subplots(figsize=(4.95, 4.0))
    title(ax, "Macro-F1 di data uji (makin tinggi makin baik)")
    hbar(ax, [label for label, _ in runs], values, len(runs) - 1, comma)
    ax.set_xlim(0, 0.9)
    fig.tight_layout()
    fig.savefig(out / "experiment_f1.png")
    plt.close(fig)


def training_curves(out):
    report, model = load("exp-e7-minilm-reddit")
    chosen = report["configuration"]["selected_epoch"]
    h = model["training_history"]
    epochs = list(range(1, len(h["loss"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.4))
    panels = ((axes[0], "Loss (makin kecil makin baik)", (("training", h["loss"], INK, "-"), ("validasi", h["val_loss"], RED, "--"))),
              (axes[1], "Skor validasi (makin besar makin baik)", (("macro-F1", h["val_macro_f1"], GREEN, "-"), ("akurasi", h["val_accuracy"], "#8A8A8A", "--"))))
    for ax, name, series in panels:
        title(ax, name)
        for k, (label, values, color, style) in enumerate(series):
            other = series[1 - k][1]
            ax.plot(epochs, values, style, color=color, marker="o", linewidth=2, markersize=5, label=label)
            for e, v, o in zip(epochs, values, other):
                above = v >= o
                ax.annotate(comma(v), (e, v), textcoords="offset points", xytext=(0, 7 if above else -13),
                            ha="center", fontsize=8, color=INK)
        low, high = ax.get_ylim()
        span = high - low
        ax.set_ylim(low - span * 0.12, high + span * 0.12)
        ax.axvline(chosen, color=GREEN, linestyle=":", linewidth=1)
        ax.text(chosen - 0.04, low - span * 0.08, "dipilih", color=GREEN, fontsize=8, ha="right", va="center", fontweight="bold")
        ax.set_xticks(epochs, [f"epoch {e}" for e in epochs])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", length=0)
        ax.legend(frameon=False, fontsize=8, loc="upper center" if name.startswith("Loss") else "upper left")
    fig.tight_layout(w_pad=3)
    fig.savefig(out / "training_curves_e7.png")
    plt.close(fig)


def confusion(out):
    _, model = load("exp-e7-minilm-reddit")
    cm = model["holdout"]["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    rows = [[v / sum(r) for v in r] for r in cm]
    ax.imshow(rows, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("g", [CARD, GREEN]), vmin=0, vmax=0.9)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i][j]}\n{rows[i][j]:.0%}", ha="center", va="center", fontsize=9,
                    color="white" if rows[i][j] > 0.45 else INK, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(4), LABELS, fontsize=8)
    ax.set_yticks(range(4), LABELS, fontsize=8)
    ax.set_xlabel("Tebakan model")
    ax.set_ylabel("Label asli")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix_e7.png")
    plt.close(fig)


def normal_by_length(out):
    names = {"<=20 words": "≤ 20 kata", "21-60 words": "21–60 kata", ">60 words": "> 60 kata"}
    keys = list(names)
    runs = [("E3 (lama)", "e3_lr1e-4", GRID), ("E7 (baru)", "e7_minilm", GREEN)]
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    title(ax, "Ketepatan mendeteksi teks Normal, per panjang teks")
    for k, (label, name, color) in enumerate(runs):
        recall = json.loads((ANALYSIS / f"{name}.json").read_text())["recall_by_word_count"]["Normal"]
        for i, key in enumerate(keys):
            x, v = i + (k - 0.5) * 0.4, recall[key]["recall"]
            ax.bar(x, v, width=0.37, color=color, label=label if i == 0 else None)
            ax.text(x, v + 0.02, f"{v:.0%}", ha="center", fontsize=10, color=GREEN if k else INK, fontweight="bold" if k else "normal")
    ax.set_xticks(range(3), [names[k] for k in keys])
    ax.set_ylim(0, 1.25)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(out / "normal_recall_by_length.png")
    plt.close(fig)


def model_comparison(out):
    models = [("TF-IDF + LR", "baseline-tfidf-lr-reddit"), ("Bi-LSTM", "baseline-bilstm-reddit"),
              ("BERT-Tiny", "exp-e6-tiny-reddit"), ("MiniLM", "exp-e7-minilm-reddit")]
    best = len(models) - 1
    val = [load(n)[1]["validation"]["macro_f1"] for _, n in models]
    test = [load(n)[1]["holdout"]["macro_f1"] for _, n in models]
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    title(ax, "Macro-F1: validasi vs data uji")
    x = range(len(models))
    ax.bar([i - 0.2 for i in x], val, width=0.38, color=LIGHT_GREEN, label="validasi")
    ax.bar([i + 0.2 for i in x], test, width=0.38, color=[GRID] * best + [GREEN], label="data uji")
    for i in x:
        ax.text(i - 0.2, val[i] + 0.008, comma(val[i]), ha="center", fontsize=8, color=MUTED)
        ax.text(i + 0.2, test[i] + 0.008, comma(test[i]), ha="center", fontsize=9, color=GREEN if i == best else INK,
                fontweight="bold" if i == best else "normal")
    ax.set_xticks(list(x), [f"{m}\nturun {comma(val[i] - test[i])}" for i, (m, _) in enumerate(models)])
    for i, label in enumerate(ax.get_xticklabels()):
        label.set_fontsize(9)
    ax.set_ylim(0.55, 0.9)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(out / "model_comparison.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BASE / "docs/figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    setup_fonts()
    for draw in (class_distribution, experiment_f1, training_curves, confusion, normal_by_length, model_comparison):
        draw(args.output)
        print("wrote", draw.__name__)


if __name__ == "__main__":
    main()
