"""Extra figures and tables for the written report.

    python -m src.visualization.report_figures
"""
import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import precision_recall_fscore_support  # noqa: E402

from src.config import (CLASSES, CNN_MODELS, DATASET_CSV, FIGURES_DIR, MODELS_DIR,  # noqa: E402
                        RAW_DIR, TABLES_DIR)
from src.features.dense_sift import dense_sift  # noqa: E402
from src.features.preprocess import (apply_clahe_bgr, denoise_bgr, read_bgr,  # noqa: E402
                                     resize_max_side, to_opponent)

COLORS = {"pizza": "#4C72B0", "steak": "#DD8452", "sushi": "#55A868"}


def dataset_samples(df, n=6, seed=3):
    fig, axes = plt.subplots(len(CLASSES), n, figsize=(1.8 * n, 1.9 * len(CLASSES)))
    for r, c in enumerate(CLASSES):
        rows = df[df.label == c].sample(n, random_state=seed)
        for j, p in enumerate(rows.path):
            img = Image.open(RAW_DIR / p).convert("RGB")
            axes[r, j].imshow(img)
            axes[r, j].set_xticks([])
            axes[r, j].set_yticks([])
        axes[r, 0].set_ylabel(c, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "dataset_samples.png", dpi=150)
    plt.close(fig)


def preprocessing_steps(path):
    img = resize_max_side(read_bgr(path), 256)
    nlm = denoise_bgr(img)
    clahe = apply_clahe_bgr(img)
    o1, o2, o3 = to_opponent(nlm)

    gray = cv2.cvtColor(nlm, cv2.COLOR_BGR2GRAY)
    _, xy, contrast = dense_sift([gray], 8, [16])
    h, w = gray.shape

    panels = [
        ("(a) resized input", cv2.cvtColor(img, cv2.COLOR_BGR2RGB), None),
        ("(b) CLAHE on L channel", cv2.cvtColor(clahe, cv2.COLOR_BGR2RGB), None),
        ("(c) NLM denoised", cv2.cvtColor(nlm, cv2.COLOR_BGR2RGB), None),
        ("(d) opponent O1 (red-green)", o1, "gray"),
        ("(e) opponent O2 (yellow-blue)", o2, "gray"),
        ("(f) opponent O3 (intensity)", o3, "gray"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6))
    axes = axes.ravel()
    for ax, (title, im, cmap) in zip(axes, panels):
        ax.imshow(im, cmap=cmap)
        ax.set_title(title, fontsize=10)

    ax = axes[6]
    ax.imshow(cv2.cvtColor(nlm, cv2.COLOR_BGR2RGB))
    keep = contrast >= 30
    ax.scatter(xy[keep, 0] * w, xy[keep, 1] * h, s=3, c="lime")
    ax.scatter(xy[~keep, 0] * w, xy[~keep, 1] * h, s=6, c="red", marker="x")
    ax.set_title(f"(g) dense grid, {(~keep).mean():.0%} flat patches removed", fontsize=10)

    ax = axes[7]
    ax.imshow(cv2.cvtColor(nlm, cv2.COLOR_BGR2RGB))
    cx, cy = 8 * (w // 16), 8 * (h // 32)  # a grid point in the upper half
    for size, col in [(8, "yellow"), (16, "cyan"), (24, "magenta")]:
        ax.add_patch(plt.Rectangle((cx - size / 2, cy - size / 2), size, size,
                                   fill=False, ec=col, lw=2, label=f"{size} px"))
    for lv, ls in [(2, "-"), (4, "--")]:
        for i in range(1, lv):
            ax.axvline(w * i / lv, color="white", ls=ls, lw=1)
            ax.axhline(h * i / lv, color="white", ls=ls, lw=1)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("(h) SIFT patch sizes + pyramid cells", fontsize=10)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "preprocessing_steps.png", dpi=150)
    plt.close(fig)


def _box(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec="#333333", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8)


def _flow(ax, steps, y, colors):
    n = len(steps)
    w, gap = 1.9, 0.3
    for i, (text, col) in enumerate(zip(steps, colors)):
        x = i * (w + gap)
        _box(ax, x, y, w, 0.9, text, col)
        if i < n - 1:
            ax.annotate("", xy=(x + w + gap - 0.03, y + 0.45), xytext=(x + w + 0.03, y + 0.45),
                        arrowprops=dict(arrowstyle="->", lw=1.3))
    return n * (w + gap)


def pipelines():
    pre, feat, enc, clf = "#DCE8F5", "#FBE3D0", "#DFF0DC", "#EADFF2"
    fig, ax = plt.subplots(figsize=(15, 3.4))
    bow = ["Image\n(resize 256 px)", "NLM\ndenoising", "Opponent colour\nchannels O1 O2 O3",
           "Dense SIFT\nstep 8, sizes 8/16/24", "Contrast\nthreshold", "k-means vocabulary\n(train fold only)",
           "Spatial pyramid\nhistogram 1/2/4", "Hellinger + L2\nnormalisation", "Linear SVM\n(nested C)"]
    width = _flow(ax, bow, 1.5, [pre, pre, pre, feat, feat, enc, enc, enc, clf])
    cnn = ["Image", "Model-specific\nresize + centre crop", "ImageNet mean/std\nnormalisation",
           "Pre-trained CNN\n(head removed)", "Pooled embedding\n+ flip TTA", "L2 + standardise\n(train fold)",
           "Linear SVM\n(nested C)"]
    _flow(ax, cnn, 0.0, [pre, pre, pre, feat, feat, enc, clf])
    ax.text(-0.1, 2.55, "Assignment 1: Dense SIFT Bag of Visual Words", fontsize=10, weight="bold")
    ax.text(-0.1, 1.05, "Assignment 2: pre-trained CNN encodings", fontsize=10, weight="bold")
    ax.set_xlim(-0.2, width)
    ax.set_ylim(-0.2, 2.8)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pipelines.png", dpi=200)
    plt.close(fig)


def ablation_chart():
    ab = pd.read_csv(TABLES_DIR / "bow_ablation.csv")
    ab = ab[ab.delta_f1.notna()].iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    cols = ["#55A868" if d > 0 else "#C44E52" for d in ab.delta_f1]
    ax.barh(ab.step, ab.delta_f1, color=cols)
    for i, (d, p) in enumerate(zip(ab.delta_f1, ab.p_vs_baseline)):
        ax.text(d + (0.002 if d >= 0 else -0.002), i, f"{d:+.3f} (p={p:.2f})",
                va="center", ha="left" if d >= 0 else "right", fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Change in macro F1 w.r.t. baseline (K = 200)")
    ax.set_xlim(-0.11, 0.11)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "bow_ablation.png", dpi=200)
    plt.close(fig)


def comparison_chart():
    sw = pd.read_csv(TABLES_DIR / "bow_vocab_sweep.csv")
    cnn = pd.read_csv(TABLES_DIR / "cnn_main_results.csv")
    rows = []
    for pipe, label in [("baseline", "BoVW baseline"), ("final", "BoVW final")]:
        r = sw[(sw.pipeline == pipe) & (sw.k == 400)].iloc[0]
        rows.append((f"{label} (K=400)", r.accuracy_mean, r.accuracy_std, r.f1_mean, r.f1_std, "#8C8C8C"))
    for _, r in cnn.iterrows():
        rows.append((r.model.split(".")[0], r.accuracy_mean, r.accuracy_std, r.f1_mean, r.f1_std, "#4C72B0"))
    df = pd.DataFrame(rows, columns=["name", "acc", "acc_sd", "f1", "f1_sd", "color"])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(df))
    ax.bar(x - 0.2, df.acc, 0.4, yerr=df.acc_sd, capsize=3, color=df.color, alpha=0.55, label="Accuracy")
    ax.bar(x + 0.2, df.f1, 0.4, yerr=df.f1_sd, capsize=3, color=df.color, label="Macro F1")
    for i, v in enumerate(df.f1):
        ax.text(i + 0.2, v + df.f1_sd[i] + 0.01, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(df.name, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylim(0.4, 1.05)
    ax.set_ylabel("mean ± std over 15 folds")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "comparison_all.png", dpi=200)
    plt.close(fig)


def per_class_table(y):
    """Per-class precision / recall / F1, mean ± std over the 3 repeats."""
    sw = pd.read_csv(TABLES_DIR / "bow_vocab_sweep.csv")
    best_k = int(sw[sw.pipeline == "final"].sort_values("f1_mean").k.iloc[-1])
    variant = pd.read_csv(TABLES_DIR / "cnn_main_results.csv").variant.iloc[0].replace("+", "_")
    runs = [(f"BoVW final (K={best_k})", MODELS_DIR / "bow" / f"final_k{best_k}_scores.npy")]
    runs += [(m, MODELS_DIR / "cnn" / f"{m.split('.')[0]}_{variant}_scores.npy") for m in CNN_MODELS]
    rows = []
    for name, path in runs:
        scores = np.load(path)
        per_rep = np.array([precision_recall_fscore_support(y, s.argmax(1), labels=range(3),
                                                            zero_division=0)[:3] for s in scores])
        for c, cname in enumerate(CLASSES):
            row = {"model": name, "class": cname}
            for m, key in enumerate(["precision", "recall", "f1"]):
                row[f"{key}_mean"] = per_rep[:, m, c].mean()
                row[f"{key}_std"] = per_rep[:, m, c].std(ddof=1)
            rows.append(row)
    pd.DataFrame(rows).to_csv(TABLES_DIR / "per_class_metrics.csv", index=False)


def compress_examples():
    """Smaller jpg copies of the big example grids, for embedding in the docx."""
    out = FIGURES_DIR / "small"
    out.mkdir(exist_ok=True)
    for p in FIGURES_DIR.glob("*.png"):
        img = Image.open(p).convert("RGB")
        if img.width > 2000:
            img = img.resize((2000, round(img.height * 2000 / img.width)), Image.LANCZOS)
        img.save(out / (p.stem + ".jpg"), quality=85)


def main():
    df = pd.read_csv(DATASET_CSV)
    dataset_samples(df)
    preprocessing_steps(df[df.label == "pizza"].path.iloc[5])
    pipelines()
    ablation_chart()
    comparison_chart()
    per_class_table(df.y.to_numpy())
    compress_examples()
    print(json.dumps(sorted(p.name for p in FIGURES_DIR.glob("*.png")), indent=1))


if __name__ == "__main__":
    main()
