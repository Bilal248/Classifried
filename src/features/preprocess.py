"""Image preprocessing used before dense SIFT.

Each step can be switched on/off so that the ablation study can measure
what it adds.
"""
import cv2
import numpy as np

from src.config import RAW_DIR

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def read_bgr(rel_path):
    img = cv2.imread(str(RAW_DIR / rel_path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"could not read {rel_path}")
    return img


def resize_max_side(img, max_side):
    # same scale for every image, otherwise SIFT patch sizes mean
    # different things on different images
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale == 1:
        return img
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=interp)


def apply_clahe_bgr(img):
    # equalise only the lightness so colours are not shifted
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = _clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def denoise_bgr(img):
    # non-local means keeps edges, which a gaussian blur would soften
    return cv2.fastNlMeansDenoisingColored(img, None, h=5, hColor=5,
                                           templateWindowSize=7, searchWindowSize=21)


def to_opponent(img):
    """Opponent colour space (van de Sande et al. 2010), scaled to uint8."""
    b, g, r = [c.astype(np.float32) for c in cv2.split(img)]
    o1 = (r - g) / np.sqrt(2)
    o2 = (r + g - 2 * b) / np.sqrt(6)
    o3 = (r + g + b) / np.sqrt(3)
    # map the fixed theoretical range of each channel to 0..255
    o1 = (o1 + 255 / np.sqrt(2)) / (2 * 255 / np.sqrt(2)) * 255
    o2 = (o2 + 510 / np.sqrt(6)) / (1020 / np.sqrt(6)) * 255
    o3 = o3 / (765 / np.sqrt(3)) * 255
    return [np.clip(c, 0, 255).astype(np.uint8) for c in (o1, o2, o3)]


def prepare(rel_path, max_side=256, clahe=False, denoise=False, color=False):
    """Returns a list of single channel uint8 images to run SIFT on."""
    img = read_bgr(rel_path)
    img = resize_max_side(img, max_side)
    if denoise:
        img = denoise_bgr(img)
    if clahe:
        img = apply_clahe_bgr(img)
    if color:
        return to_opponent(img)
    return [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)]
