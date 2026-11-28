import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

from src.config import CLASSES, RAW_DIR, SEED  # noqa: E402

sns.set_theme(style="whitegrid", context="paper")


def cv_confusion(y, scores):
    """Confusion matrix summed over the repeats (each image is counted once per repeat)."""
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for rep_scores in scores:
        cm += confusion_matrix(y, rep_scores.argmax(1), labels=range(len(CLASSES)))
    return cm


def plot_confusion(cm, title, ax=None, save=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
    pct = cm / cm.sum(axis=1, keepdims=True)
    labels = np.array([[f"{c}\n{p:.1%}" for c, p in zip(rc, rp)] for rc, rp in zip(cm, pct)])
    sns.heatmap(pct, annot=labels, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False,
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax, square=True)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=9)
    if own:
        fig.tight_layout()
        fig.savefig(save, dpi=200)
        plt.close(fig)


def plot_confusion_grid(items, save, ncols=5):
    """items: list of (title, cm)"""
    nrows = int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.5 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (title, cm) in zip(axes, items):
        plot_confusion(cm, title, ax=ax)
    for ax in axes[len(items):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(save, dpi=200)
    plt.close(fig)


def pick_examples(y, mean_scores, cls, n=10):
    """Positives: correct predictions of `cls` with the highest score.
    Negatives: images of another class predicted as `cls` with the highest
    score (confident false positives). If there are fewer than n of those,
    the remaining slots are the highest scoring non-`cls` images."""
    pred = mean_scores.argmax(1)
    s = mean_scores[:, cls]
    order = np.argsort(-s)
    pos = [i for i in order if y[i] == cls and pred[i] == cls][:n]
    neg = [i for i in order if y[i] != cls and pred[i] == cls][:n]
    n_fp = len(neg)
    neg += [i for i in order if y[i] != cls and i not in neg][: n - len(neg)]
    return pos, neg, n_fp


def _thumb(path, size=160):
    img = Image.open(RAW_DIR / path).convert("RGB")
    img.thumbnail((size, size))
    canvas = Image.new("RGB", (size, size), "white")
    canvas.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
    return canvas


def plot_examples(paths, y, mean_scores, title, save, n=10):
    fig, axes = plt.subplots(2 * len(CLASSES), n, figsize=(1.6 * n, 2.0 * 2 * len(CLASSES)))
    for c, name in enumerate(CLASSES):
        pos, neg, n_fp = pick_examples(y, mean_scores, c, n)
        for row, (idx, kind) in enumerate([(pos, "positive"), (neg, "negative")]):
            r = 2 * c + row
            for j in range(n):
                ax = axes[r, j]
                ax.set_xticks([])
                ax.set_yticks([])
                if j >= len(idx):
                    ax.axis("off")
                    continue
                i = idx[j]
                ax.imshow(_thumb(paths[i]))
                wrong = kind == "negative" and j < n_fp
                color = "tab:green" if kind == "positive" else ("tab:red" if wrong else "tab:orange")
                for sp in ax.spines.values():
                    sp.set_edgecolor(color)
                    sp.set_linewidth(3)
                ax.set_title(f"{CLASSES[y[i]]}  {mean_scores[i, c]:+.2f}", fontsize=7)
            axes[r, 0].set_ylabel(f"{name}\n{kind}", fontsize=9)
    fig.suptitle(title + "\n(green: top positives, red: confident false positives, "
                 "orange: highest scoring correctly rejected negatives)", fontsize=10)
    fig.tight_layout()
    fig.savefig(save, dpi=150)
    plt.close(fig)


def plot_vocab_curve(df, save):
    """df columns: pipeline, k, f1_mean, f1_std, accuracy_mean, accuracy_std"""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for ax, metric in zip(axes, ["accuracy", "f1"]):
        for name, g in df.groupby("pipeline", sort=False):
            g = g.sort_values("k")
            ax.errorbar(g.k, g[f"{metric}_mean"], yerr=g[f"{metric}_std"],
                        marker="o", capsize=3, label=name)
        ax.set_xscale("log")
        ax.set_xticks(sorted(df.k.unique()))
        ax.set_xticklabels(sorted(df.k.unique()))
        ax.set_xlabel("Number of visual words (K)")
        ax.set_title("Macro F1" if metric == "f1" else "Accuracy")
    axes[0].set_ylabel("mean ± std over 15 folds")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save, dpi=200)
    plt.close(fig)


def plot_tsne_grid(items, y, save, ncols=3):
    """items: list of (title, X)"""
    nrows = int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.6 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (title, X) in zip(axes, items):
        emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED).fit_transform(X)
        for c, name in enumerate(CLASSES):
            m = y == c
            ax.scatter(emb[m, 0], emb[m, 1], s=10, label=name, alpha=0.8)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[len(items):]:
        ax.axis("off")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save, dpi=200)
    plt.close(fig)
