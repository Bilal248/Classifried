"""Dense SIFT descriptors on a regular grid, cached to data/interim."""
import logging

import cv2
import numpy as np
from tqdm import tqdm

from src.config import INTERIM_DIR
from src.features.preprocess import prepare

log = logging.getLogger(__name__)

_sift = cv2.SIFT_create()


def grid_keypoints(h, w, step, sizes):
    kps = []
    for size in sizes:
        half = size // 2
        for y in range(half, h - half + 1, step):
            for x in range(half, w - half + 1, step):
                kps.append(cv2.KeyPoint(float(x), float(y), float(size)))
    return kps


def patch_contrast(gray, kps):
    """Mean gradient magnitude inside each keypoint's patch.

    OpenCV normalises every SIFT descriptor to unit length, so a flat patch
    (plate, cheese, rice) gives a descriptor made of amplified noise. Like the
    contrast threshold in VLFeat's PHOW, we keep this value so flat patches
    can be removed later.
    """
    g = gray.astype(np.float32)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    integral = cv2.integral(mag)
    out = np.empty(len(kps), dtype=np.float32)
    for i, kp in enumerate(kps):
        x, y, half = int(kp.pt[0]), int(kp.pt[1]), int(kp.size) // 2
        x0, y0 = max(x - half, 0), max(y - half, 0)
        x1, y1 = min(x + half, g.shape[1]), min(y + half, g.shape[0])
        total = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
        out[i] = total / ((x1 - x0) * (y1 - y0))
    return out


def dense_sift(channels, step=8, sizes=(16,)):
    """SIFT at fixed grid points. For colour input the descriptors of the three
    channels are concatenated (384-d). The last channel is the intensity one
    (gray or O3) and is used for the contrast value."""
    h, w = channels[0].shape
    kps = grid_keypoints(h, w, step, sizes)
    descs = []
    for ch in channels:
        kps_out, d = _sift.compute(ch, kps)
        descs.append(d)
    xy = np.array([kp.pt for kp in kps_out], dtype=np.float32)
    xy[:, 0] /= w
    xy[:, 1] /= h
    return np.hstack(descs), xy, patch_contrast(channels[-1], kps_out)


def variant_name(cfg):
    parts = [f"s{cfg['max_side']}", f"st{cfg['step']}", "sz" + "-".join(map(str, cfg["sizes"]))]
    if cfg["clahe"]:
        parts.append("clahe")
    if cfg["denoise"]:
        parts.append("nlm")
    if cfg["color"]:
        parts.append("opp")
    return "_".join(parts)


def extract_all(paths, cfg):
    name = variant_name(cfg)
    cache = INTERIM_DIR / "sift" / f"{name}.npz"
    if cache.exists():
        data = np.load(cache)
        splits = np.cumsum(data["counts"])[:-1]
        return [np.split(data[k], splits) for k in ("desc", "xy", "contrast")]

    log.info("extracting dense SIFT: %s", name)
    desc, xy, contrast = [], [], []
    for p in tqdm(paths, desc=name, leave=False):
        channels = prepare(p, cfg["max_side"], cfg["clahe"], cfg["denoise"], cfg["color"])
        d, pts, c = dense_sift(channels, cfg["step"], cfg["sizes"])
        desc.append(d.astype(np.float16))  # SIFT values are integers 0..255, so this is lossless
        xy.append(pts)
        contrast.append(c)

    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, desc=np.vstack(desc), xy=np.vstack(xy), contrast=np.concatenate(contrast),
             counts=np.array([len(d) for d in desc]))
    return desc, xy, contrast


def load_or_extract(paths, cfg):
    """Returns (list of descriptor arrays, list of xy arrays), one per image.
    Patches with mean gradient below cfg['min_contrast'] are dropped."""
    desc, xy, contrast = extract_all(paths, cfg)
    thr = cfg.get("min_contrast", 0)
    if thr <= 0:
        return desc, xy
    out_d, out_xy = [], []
    for d, pts, c in zip(desc, xy, contrast):
        keep = c >= thr
        if keep.sum() < 50:  # very smooth image, keep its 50 strongest patches
            keep = np.argsort(-c)[:50]
        out_d.append(d[keep])
        out_xy.append(pts[keep])
    return out_d, out_xy
