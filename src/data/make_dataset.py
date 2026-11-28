"""Merge the given train/test folders into one table of images.

The original split is kept as a column only for reference, the experiments
use repeated stratified 5-fold CV on the full set.
"""
import hashlib
import logging

import pandas as pd
from PIL import Image

from src.config import CLASSES, DATASET_CSV, RAW_DIR, TABLES_DIR

log = logging.getLogger(__name__)


def file_md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def build_table():
    rows = []
    for split in ["train", "test"]:
        for label in CLASSES:
            for path in sorted((RAW_DIR / split / label).glob("*.jpg")):
                with Image.open(path) as img:
                    w, h = img.size
                    mode = img.mode
                rows.append({
                    "path": str(path.relative_to(RAW_DIR)),
                    "label": label,
                    "y": CLASSES.index(label),
                    "orig_split": split,
                    "width": w,
                    "height": h,
                    "mode": mode,
                    "md5": file_md5(path),
                })
    return pd.DataFrame(rows)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    df = build_table()

    # exact duplicates would leak between folds, so check for them
    dups = df[df.duplicated("md5", keep=False)]
    if len(dups):
        log.warning("found %d duplicate files:\n%s", len(dups), dups[["path", "md5"]])
        df = df.drop_duplicates("md5").reset_index(drop=True)
    else:
        log.info("no duplicate images found")

    DATASET_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATASET_CSV, index=False)

    summary = df.groupby(["label", "orig_split"]).size().unstack(fill_value=0)
    summary["total"] = summary.sum(axis=1)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TABLES_DIR / "dataset_summary.csv")

    log.info("saved %d images to %s", len(df), DATASET_CSV)
    log.info("\n%s", summary)
    log.info("image size (w x h): min %dx%d, max %dx%d",
             df.width.min(), df.height.min(), df.width.max(), df.height.max())
    log.info("colour modes: %s", df["mode"].value_counts().to_dict())


if __name__ == "__main__":
    main()
