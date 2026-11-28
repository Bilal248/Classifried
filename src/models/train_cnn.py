"""Assignment 2: pre-trained CNN embeddings + Linear SVM.

    python -m src.models.train_cnn extract    # embeddings for the 5 models
    python -m src.models.train_cnn evaluate   # repeated stratified 5-fold CV
    python -m src.models.train_cnn figures    # confusion matrices, examples, t-SNE, tests
"""
import logging
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from src.config import CNN_MODELS, DATASET_CSV, FIGURES_DIR, MODELS_DIR, TABLES_DIR
from src.features.cnn_features import extract_model, get_variant
from src.models.evaluate import corrected_ttest, oof_predictions, run_cv, summarise
from src.visualization import visualize as viz

log = logging.getLogger(__name__)

RESULTS_DIR = MODELS_DIR / "cnn"
VARIANTS = ["crop", "crop+flip", "full", "full+flip"]


def short(name):
    return name.split(".")[0]


def load_data():
    df = pd.read_csv(DATASET_CSV)
    return df, df.path.tolist(), df.y.to_numpy()


def features(name, variant, paths):
    # L2 normalising each embedding is per image, so it cannot leak between folds.
    # The StandardScaler inside the SVM pipeline is fit on the training fold only.
    return normalize(get_variant(extract_model(name, paths), variant))


def run_extract():
    _, paths, _ = load_data()
    for name in CNN_MODELS:
        extract_model(name, paths)


def run_evaluate():
    _, paths, y = load_data()
    rows = []
    for name in CNN_MODELS:
        for variant in VARIANTS:
            X = features(name, variant, paths)
            res = run_cv(y, lambda tr, te, seed: (X[tr], X[te]), scale=True, tune_c=True)
            tag = f"{short(name)}_{variant.replace('+', '_')}"
            res["folds"].to_csv(RESULTS_DIR / f"{tag}_folds.csv", index=False)
            np.save(RESULTS_DIR / f"{tag}_scores.npy", res["scores"])
            s = summarise(res["folds"], name)
            s["variant"] = variant
            s["dim"] = X.shape[1]
            rows.append(s)
            log.info("%-32s %-10s acc %.3f±%.3f  f1 %.3f±%.3f", name, variant,
                     s["accuracy_mean"], s["accuracy_std"], s["f1_mean"], s["f1_std"])
    out = pd.DataFrame(rows)
    out.to_csv(TABLES_DIR / "cnn_all_variants.csv", index=False)

    # one preprocessing for all models, so the comparison between models is fair
    best_variant = out.groupby("variant").f1_mean.mean().idxmax()
    log.info("variant with best mean F1 over models: %s", best_variant)
    main = out[out.variant == best_variant]
    main.to_csv(TABLES_DIR / "cnn_main_results.csv", index=False)


def load_folds(tag):
    return pd.read_csv(RESULTS_DIR / f"{tag}_folds.csv")


def make_figures():
    _, paths, y = load_data()
    main = pd.read_csv(TABLES_DIR / "cnn_main_results.csv")
    variant = main.variant.iloc[0]
    vtag = variant.replace("+", "_")

    cms, tsne_items = [], []
    for name in CNN_MODELS:
        tag = f"{short(name)}_{vtag}"
        scores = np.load(RESULTS_DIR / f"{tag}_scores.npy")
        cms.append((name, viz.cv_confusion(y, scores)))
        mean_scores, _ = oof_predictions(scores)
        viz.plot_examples(paths, y, mean_scores, f"{name} + Linear SVM ({variant})",
                          FIGURES_DIR / f"cnn_{short(name)}_examples.png")
        tsne_items.append((short(name), features(name, variant, paths)))
    viz.plot_confusion_grid(cms, FIGURES_DIR / "cnn_confusion.png", ncols=5)

    bow_x = MODELS_DIR / "bow" / "best_bow_features.npy"
    if bow_x.exists():
        tsne_items.append(("Dense SIFT BoW (best)", np.load(bow_x)))
    viz.plot_tsne_grid(tsne_items, y, FIGURES_DIR / "cnn_tsne.png", ncols=3)

    # pairwise corrected resampled t-test on the per-fold macro F1
    folds = {short(n): load_folds(f"{short(n)}_{vtag}").f1.to_numpy() for n in CNN_MODELS}
    sweep = TABLES_DIR / "bow_vocab_sweep.csv"
    if sweep.exists():
        sw = pd.read_csv(sweep)
        best_k = int(sw[sw.pipeline == "final"].sort_values("f1_mean").k.iloc[-1])
        folds[f"BoW (K={best_k})"] = pd.read_csv(MODELS_DIR / "bow" / f"final_k{best_k}_folds.csv").f1.to_numpy()
    names = list(folds)
    pvals = pd.DataFrame(np.nan, index=names, columns=names)
    for a in names:
        for b in names:
            if a != b:
                pvals.loc[a, b] = corrected_ttest(folds[a], folds[b])[1]
    pvals.to_csv(TABLES_DIR / "significance_pvalues.csv")
    log.info("p-values (corrected resampled t-test, macro F1):\n%s", pvals.round(4))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for d in [RESULTS_DIR, TABLES_DIR, FIGURES_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    steps = {"extract": run_extract, "evaluate": run_evaluate, "figures": make_figures}
    for arg in sys.argv[1:] or ["extract", "evaluate", "figures"]:
        steps[arg]()
