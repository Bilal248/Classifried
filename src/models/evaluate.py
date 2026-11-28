"""Repeated stratified k-fold evaluation shared by both assignments."""
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.config import C_GRID, INNER_SPLITS, N_REPEATS, N_SPLITS, SEED

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def make_svm(scale, tune_c, seed):
    svm = LinearSVC(C=1.0, max_iter=20000, random_state=seed)
    model = make_pipeline(StandardScaler(), svm) if scale else make_pipeline(svm)
    if not tune_c:
        return model
    inner = StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=seed)
    return GridSearchCV(model, {"linearsvc__C": C_GRID}, cv=inner,
                        scoring="f1_macro", n_jobs=-1)


def run_cv(y, make_features, scale=False, tune_c=True, n_classes=3):
    """make_features(train_idx, test_idx, seed) -> (X_train, X_test).

    Features are built inside the loop so that anything learned from data
    (e.g. the visual vocabulary) only sees the training fold.
    """
    y = np.asarray(y)
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    scores = np.zeros((N_REPEATS, len(y), n_classes), dtype=np.float32)
    rows = []

    for i, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y)):
        rep, fold = divmod(i, N_SPLITS)
        Xtr, Xte = make_features(tr, te, SEED + i)

        clf = make_svm(scale, tune_c, SEED + i)
        clf.fit(Xtr, y[tr])
        pred = clf.predict(Xte)
        scores[rep, te] = clf.decision_function(Xte)

        p, r, f, _ = precision_recall_fscore_support(y[te], pred, average="macro", zero_division=0)
        best_c = clf.best_params_["linearsvc__C"] if tune_c else 1.0
        rows.append({"repeat": rep, "fold": fold, "accuracy": accuracy_score(y[te], pred),
                     "precision": p, "recall": r, "f1": f, "C": best_c})

    return {"folds": pd.DataFrame(rows), "scores": scores}


def summarise(folds, name):
    out = {"model": name}
    for m in ["accuracy", "precision", "recall", "f1"]:
        out[f"{m}_mean"] = folds[m].mean()
        out[f"{m}_std"] = folds[m].std(ddof=1)
    out["C_mode"] = folds["C"].mode().iloc[0]
    return out


def oof_predictions(scores):
    """Average the out-of-fold decision scores over the repeats."""
    mean_scores = scores.mean(axis=0)
    return mean_scores, mean_scores.argmax(axis=1)


def corrected_ttest(a, b, test_frac=1 / N_SPLITS):
    """Corrected resampled t-test (Nadeau & Bengio 2003, Bouckaert & Frank 2004).
    The normal paired t-test is too optimistic for CV because the training
    sets overlap between folds."""
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / k + test_frac / (1 - test_frac)) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return t, p
