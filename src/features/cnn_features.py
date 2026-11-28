"""Image embeddings from ImageNet pre-trained CNNs (timm / Hugging Face hub).

The classification head is removed (num_classes=0) so the model returns the
globally pooled features of the last stage. Every model gets its own
preprocessing (input size, resize/crop ratio, interpolation, mean/std) read
from its pretrained config, because using the wrong normalisation for a
model is a common silent mistake.
"""
import logging

import numpy as np
import timm
import torch
from PIL import Image
from timm.data import create_transform, resolve_data_config
from torchvision import transforms as T
from tqdm import tqdm

from src.config import PROCESSED_DIR, RAW_DIR

log = logging.getLogger(__name__)

CACHE_DIR = PROCESSED_DIR / "cnn"


def build_transforms(cfg):
    """Two ways of feeding the image:
    crop - the model's own eval transform (resize + centre crop)
    full - resize the whole image to the input size, nothing is cut off
    """
    crop = create_transform(**cfg, is_training=False)
    size = cfg["input_size"][1:]
    interp = T.InterpolationMode.BICUBIC if cfg["interpolation"] == "bicubic" else T.InterpolationMode.BILINEAR
    full = T.Compose([
        T.Resize(size, interpolation=interp),
        T.ToTensor(),
        T.Normalize(cfg["mean"], cfg["std"]),
    ])
    return {"crop": crop, "full": full}


@torch.no_grad()
def embed(model, tf, paths, batch_size=16):
    orig, flip = [], []
    for i in tqdm(range(0, len(paths), batch_size), leave=False):
        batch = torch.stack([tf(Image.open(RAW_DIR / p).convert("RGB")) for p in paths[i:i + batch_size]])
        orig.append(model(batch).numpy())
        flip.append(model(torch.flip(batch, dims=[3])).numpy())  # horizontal flip
    return np.vstack(orig), np.vstack(flip)


def extract_model(name, paths):
    out = CACHE_DIR / f"{name}.npz"
    if out.exists():
        return dict(np.load(out))

    log.info("loading %s", name)
    model = timm.create_model(name, pretrained=True, num_classes=0).eval()
    cfg = resolve_data_config({}, model=model)
    log.info("  data config: %s", cfg)

    feats = {}
    for mode, tf in build_transforms(cfg).items():
        feats[f"{mode}_orig"], feats[f"{mode}_flip"] = embed(model, tf, paths)
    log.info("  embedding dim: %d", feats["crop_orig"].shape[1])

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(out, **feats)
    return feats


def get_variant(feats, variant):
    """variant is e.g. 'crop', 'crop+flip', 'full', 'full+flip'."""
    mode, _, tta = variant.partition("+")
    X = feats[f"{mode}_orig"]
    if tta == "flip":
        X = (X + feats[f"{mode}_flip"]) / 2
    return X
