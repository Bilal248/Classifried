"""Visual vocabulary + Bag of Words histograms (with optional spatial pyramid)."""
import numpy as np
from sklearn.cluster import MiniBatchKMeans


def root_sift(desc, eps=1e-7):
    # Arandjelovic & Zisserman 2012: L1 normalise then square root,
    # so euclidean distance behaves like the Hellinger kernel
    desc = desc / (np.abs(desc).sum(axis=1, keepdims=True) + eps)
    return np.sqrt(desc)


def prep_desc(desc, use_root):
    desc = desc.astype(np.float32)
    return root_sift(desc) if use_root else desc


def fit_vocabulary(desc_list, idx, k, use_root, per_image=400, seed=0):
    """K-means on descriptors from the training images only."""
    rng = np.random.default_rng(seed)
    sample = []
    for i in idx:
        d = desc_list[i]
        take = rng.choice(len(d), size=min(per_image, len(d)), replace=False)
        sample.append(d[take])
    sample = prep_desc(np.vstack(sample), use_root)
    km = MiniBatchKMeans(n_clusters=k, batch_size=4096, n_init=3,
                         max_iter=200, random_state=seed)
    km.fit(sample)
    return km


def assign_words(km, desc_list, use_root):
    return [km.predict(prep_desc(d, use_root)) for d in desc_list]


def pyramid_histogram(words, xy, k, levels):
    """Spatial pyramid of Lazebnik et al. 2006. levels=0 means plain BoW.
    Finer levels get larger weights, as in the original paper."""
    feats = []
    for level in range(levels + 1):
        cells = 2 ** level
        cx = np.minimum((xy[:, 0] * cells).astype(int), cells - 1)
        cy = np.minimum((xy[:, 1] * cells).astype(int), cells - 1)
        cell_id = cy * cells + cx
        hist = np.bincount(cell_id * k + words, minlength=cells * cells * k).astype(np.float32)
        hist /= len(words)
        if levels > 0:
            weight = 1 / 2 ** levels if level == 0 else 1 / 2 ** (levels - level + 1)
            hist *= weight
        feats.append(hist)
    return np.concatenate(feats)


def normalise(X, method):
    X = X / (X.sum(axis=1, keepdims=True) + 1e-12)  # L1
    if method == "hellinger":
        X = np.sqrt(X)
        X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return X


def encode(word_list, xy_list, k, levels=0, norm="l1"):
    X = np.vstack([pyramid_histogram(w, xy, k, levels) for w, xy in zip(word_list, xy_list)])
    return normalise(X, norm)
