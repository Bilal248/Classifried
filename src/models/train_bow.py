"""Assignment 1: Dense SIFT + Bag of Visual Words + Linear SVM.

    python -m src.models.train_bow ablation   # preprocessing ablation at K=200
    python -m src.models.train_bow sweep      # K in (10, 50, 100, 200, 400)
    python -m src.models.train_bow figures    # confusion matrices, examples, t-SNE
"""
import json
import logging
import sys
import time

import numpy as np
import pandas as pd

from src.config import (CLASSES, DATASET_CSV, FIGURES_DIR, MODELS_DIR, TABLES_DIR,
                        VOCAB_SIZES)
from src.features import bow
from src.features.dense_sift import load_or_extract
from src.models.evaluate import corrected_ttest, oof_predictions, run_cv, summarise
from src.visualization import visualize as viz

log = logging.getLogger(__name__)

RESULTS_DIR = MODELS_DIR / "bow"

BASELINE = {"max_side": 256, "step": 8, "sizes": [16], "clahe": False, "denoise": False,
            "color": False, "root": False, "norm": "l1", "levels": 0, "min_contrast": 0}

# add-one ablation: every component is added on its own to the baseline,
# all runs use the same 15 folds so they can be compared pairwise
COMPONENTS = [
    ("CLAHE", {"clahe": True}),
    ("NLM denoising", {"denoise": True}),
    ("contrast threshold", {"min_contrast": 30}),
    ("multi-scale (8,16,24)", {"sizes": [8, 16, 24]}),
    ("RootSIFT", {"root": True}),
    ("Hellinger hist. norm", {"norm": "hellinger"}),
    ("spatial pyramid (L=2)", {"levels": 2}),
    ("opponent colour SIFT", {"color": True}),
]
ABLATION_K = 200


def final_config():
    """Final pipeline = baseline + every component with a positive mean F1 gain."""
    path = TABLES_DIR / "bow_final_config.json"
    if path.exists():
        return json.loads(path.read_text())
    raise SystemExit("run the ablation first")


def load_data():
    df = pd.read_csv(DATASET_CSV)
    return df, df.path.tolist(), df.y.to_numpy()


def evaluate_config(cfg, k, paths, y, name):
    desc, xy = load_or_extract(paths, cfg)

    def make_features(tr, te, seed):
        km = bow.fit_vocabulary(desc, tr, k, cfg["root"], seed=seed)
        words = bow.assign_words(km, desc, cfg["root"])
        X = bow.encode(words, xy, k, cfg["levels"], cfg["norm"])
        return X[tr], X[te]

    t0 = time.time()
    res = run_cv(y, make_features, scale=False, tune_c=True)
    res["folds"].to_csv(RESULTS_DIR / f"{name}_folds.csv", index=False)
    np.save(RESULTS_DIR / f"{name}_scores.npy", res["scores"])
    s = summarise(res["folds"], name)
    log.info("%-40s K=%3d  acc %.3f±%.3f  f1 %.3f±%.3f  (%.0fs)", name, k, s["accuracy_mean"],
             s["accuracy_std"], s["f1_mean"], s["f1_std"], time.time() - t0)
    return s, res


def run_ablation():
    df, paths, y = load_data()
    base, base_res = evaluate_config(BASELINE, ABLATION_K, paths, y, "ablation_baseline")
    base["step"] = "Baseline (gray, 1 scale, L1)"
    rows = [base]
    final = dict(BASELINE)

    for i, (label, change) in enumerate(COMPONENTS):
        cfg = {**BASELINE, **change}
        s, res = evaluate_config(cfg, ABLATION_K, paths, y, f"ablation_{i}")
        s["step"] = "+ " + label
        s["delta_f1"] = s["f1_mean"] - base["f1_mean"]
        s["p_vs_baseline"] = corrected_ttest(res["folds"].f1, base_res["folds"].f1)[1]
        s["kept"] = s["delta_f1"] > 0
        if s["kept"]:
            final.update(change)
        rows.append(s)

    # the kept components together
    s, res = evaluate_config(final, ABLATION_K, paths, y, "ablation_final")
    s["step"] = "Final (all kept components)"
    s["delta_f1"] = s["f1_mean"] - base["f1_mean"]
    s["p_vs_baseline"] = corrected_ttest(res["folds"].f1, base_res["folds"].f1)[1]
    rows.append(s)

    pd.DataFrame(rows).to_csv(TABLES_DIR / "bow_ablation.csv", index=False)
    (TABLES_DIR / "bow_final_config.json").write_text(json.dumps(final, indent=2))
    log.info("final config: %s", final)


def run_sweep():
    df, paths, y = load_data()
    rows = []
    for pipe_name, cfg in [("baseline", BASELINE), ("final", final_config())]:
        for k in VOCAB_SIZES:
            s, _ = evaluate_config(cfg, k, paths, y, f"{pipe_name}_k{k}")
            s["pipeline"] = pipe_name
            s["k"] = k
            rows.append(s)
    pd.DataFrame(rows).to_csv(TABLES_DIR / "bow_vocab_sweep.csv", index=False)


def make_figures():
    df, paths, y = load_data()
    sweep = pd.read_csv(TABLES_DIR / "bow_vocab_sweep.csv")
    viz.plot_vocab_curve(sweep, FIGURES_DIR / "bow_vocab_sweep.png")

    for pipe_name in ["baseline", "final"]:
        items = []
        for k in VOCAB_SIZES:
            scores = np.load(RESULTS_DIR / f"{pipe_name}_k{k}_scores.npy")
            items.append((f"{pipe_name}, K={k}", viz.cv_confusion(y, scores)))
        viz.plot_confusion_grid(items, FIGURES_DIR / f"bow_{pipe_name}_confusion.png")

    best = sweep[sweep.pipeline == "final"].sort_values("f1_mean").iloc[-1]
    k = int(best.k)
    scores = np.load(RESULTS_DIR / f"final_k{k}_scores.npy")
    viz.plot_confusion(viz.cv_confusion(y, scores), f"BoW final pipeline, K={k}",
                       save=FIGURES_DIR / "bow_best_confusion.png")
    mean_scores, _ = oof_predictions(scores)
    viz.plot_examples(paths, y, mean_scores, f"Dense SIFT BoW (final pipeline, K={k})",
                      FIGURES_DIR / "bow_best_examples.png")

    # t-SNE of the BoW vectors. The vocabulary here is fit on all images,
    # this is only for visualisation and not used for any reported number.
    cfg = final_config()
    desc, xy = load_or_extract(paths, cfg)
    km = bow.fit_vocabulary(desc, np.arange(len(paths)), k, cfg["root"])
    X = bow.encode(bow.assign_words(km, desc, cfg["root"]), xy, k, cfg["levels"], cfg["norm"])
    viz.plot_tsne_grid([(f"BoW final, K={k}", X)], y, FIGURES_DIR / "bow_tsne.png", ncols=1)
    np.save(RESULTS_DIR / "best_bow_features.npy", X)
    log.info("best K = %d, classes = %s", k, CLASSES)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for d in [RESULTS_DIR, TABLES_DIR, FIGURES_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    steps = {"ablation": run_ablation, "sweep": run_sweep, "figures": make_figures}
    for arg in sys.argv[1:] or ["ablation", "sweep", "figures"]:
        steps[arg]()
