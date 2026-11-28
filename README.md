Classifried
==============================

Computer Vision assignment: food image classification (pizza / steak / sushi) with

1. **Assignment 1** – Dense SIFT features in a Bag of Visual Words + Linear SVM, evaluated for
   K = 10, 50, 100, 200, 400 visual words.
2. **Assignment 2** – embeddings from 5 ImageNet pre-trained CNNs (Hugging Face / `timm`) + Linear SVM.

Both are evaluated the same way: the given train and test folders are merged (300 images) and
evaluated with **Repeated Stratified 5-Fold CV (3 repeats = 15 folds)**. We report mean ± std of
macro precision, recall, F1 and accuracy, a confusion matrix, and the 10 most confident positive
and negative images for each class.

Dataset
-------

`data/raw/pizza_steak_sushi` (a subset of Food-101, already resized so the longer side is at most 512 px).

| class | train | test | total |
|-------|------:|-----:|------:|
| pizza | 78 | 25 | 103 |
| steak | 75 | 19 | 94 |
| sushi | 72 | 31 | 103 |
| **all** | 225 | 75 | **300** |

`make data` writes `data/processed/dataset.csv` (one row per image) and checks for exact duplicate
files (md5), because a duplicate in both the train and test folds would inflate the scores. No
duplicates were found.

Method
------

### Evaluation protocol (both assignments)

* `RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)`.
* Everything learned from data is fit **inside the training fold only**: the k-means vocabulary,
  the feature scaler and the SVM `C`.
* `C` is picked by nested CV (3-fold, inside the training fold) from {0.001, 0.01, 0.1, 1, 10, 100}
  using macro F1.
* Classifier: `sklearn.svm.LinearSVC` (one-vs-rest).
* Confidence of an image = its out-of-fold SVM decision score, averaged over the 3 repeats.
* Confusion matrices are summed over the 3 repeats, so each image is counted 3 times.
* **Positives** for class c are correctly classified c images with the highest score for c.
  **Negatives** are confident false positives (images of another class that the SVM put in c with
  the highest score). If a class has fewer than 10 false positives, the remaining slots are
  filled with the highest-scoring non-c images, which are drawn in orange.
* Models are compared with the corrected resampled t-test (Nadeau & Bengio, 2003) on the per-fold
  macro F1. A plain paired t-test is too optimistic here because the CV training sets overlap.

### Assignment 1 – Dense SIFT Bag of Words

| step | what | why |
|------|------|-----|
| resize | longer side = 256 px (INTER_AREA) | the same SIFT patch size covers the same part of every image |
| CLAHE | on the L channel of LAB, clip 2.0, 8×8 tiles | evens out lighting and contrast between photos |
| denoising | non-local means (OpenCV) | removes JPEG and sensor noise while keeping edges |
| dense SIFT | grid step 8 px, patch size 16, or 8/16/24 (multi-scale, as in PHOW) | dense sampling works better than keypoint detection for scene and object categories (Fei-Fei & Perona 2005; Nowak et al. 2006) |
| contrast threshold | drop patches with mean Sobel gradient < 30 (≈ the flattest 20 %) | OpenCV gives flat patches a unit-length descriptor made of noise; VLFeat's PHOW removes them the same way |
| RootSIFT | L1 normalise + square root | Hellinger kernel comparison of descriptors (Arandjelović & Zisserman 2012) |
| vocabulary | MiniBatchKMeans, 400 random descriptors per training image | rebuilt in every fold, so there is no leakage |
| histogram | L1, or Hellinger (sqrt + L2) | power normalisation reduces the effect of bursty words (Perronnin et al. 2010) |
| spatial pyramid | levels 1×1, 2×2, 4×4 with the original weights | adds rough layout information (Lazebnik et al. 2006) |
| colour | opponent colour SIFT (384-d) | colour separates these food classes well (van de Sande et al. 2010) |

The **ablation study** (K = 200) is an *add-one* design. Each component is added **on its own**
to the baseline (grayscale, 256 px, single-scale SIFT, L1 histogram), and all runs use the same
15 folds, so every component gets a paired ΔF1 and a corrected t-test p-value against the
baseline. The final pipeline is the baseline plus every component with a positive mean ΔF1, and
that combination is evaluated as well. The baseline and the final pipeline are then evaluated
for all vocabulary sizes.

A greedy cumulative ablation was tried first and dropped. The fold-to-fold std (≈ 0.07) was
larger than most of the differences between steps, so a "keep if F1 does not drop" rule was
deciding on noise. Note that the components were chosen with the same CV that reports the final
score, so the final BoW number may be slightly optimistic. The baseline numbers are not
affected by this.

### Assignment 2 – Pre-trained CNN embeddings

| model (Hugging Face `timm/…`) | pre-training | embedding dim |
|---|---|---|
| `resnet50.a1_in1k` | ImageNet-1K | 2048 |
| `efficientnet_b0.ra_in1k` | ImageNet-1K | 1280 |
| `densenet121.tv_in1k` | ImageNet-1K | 1024 |
| `convnext_tiny.fb_in22k_ft_in1k` | ImageNet-22K (21K classes), fine-tuned on 1K | 768 |
| `resnetv2_50x1_bit.goog_in21k` | ImageNet-21K (BiT-M) | 2048 |

* The classification head is removed (`num_classes=0`) and the globally pooled features are used.
* Each model gets its **own** preprocessing (input size, crop ratio, interpolation, mean/std),
  read with `timm.data.resolve_data_config`.
* Preprocessing variants that were compared: `crop` (the model's eval transform: resize + centre
  crop), `full` (resize the whole image, nothing cut off), and each of these with horizontal-flip
  test-time augmentation (`+flip`, average of the two embeddings).
* Embeddings are L2 normalised, then standardised (fit on the training fold) before the SVM.
* All models are reported with the same preprocessing variant, the one with the best mean F1 over
  the five models.

Results
-------

All numbers are mean ± std over 15 folds (macro-averaged precision, recall and F1). The full
tables are in `reports/tables/results.md`, and the per-fold values are in `models/`.

### Assignment 1 – Dense SIFT BoW + Linear SVM

| K | Baseline acc. | Baseline F1 | **Final acc.** | **Final F1** |
|--:|---|---|---|---|
| 10 | 0.467 ± 0.089 | 0.451 ± 0.093 | 0.560 ± 0.066 | 0.547 ± 0.068 |
| 50 | 0.570 ± 0.054 | 0.567 ± 0.054 | 0.618 ± 0.050 | 0.610 ± 0.052 |
| 100 | 0.571 ± 0.055 | 0.566 ± 0.057 | 0.658 ± 0.058 | 0.654 ± 0.059 |
| 200 | 0.599 ± 0.075 | 0.595 ± 0.075 | 0.661 ± 0.062 | 0.657 ± 0.063 |
| 400 | 0.606 ± 0.062 | 0.603 ± 0.065 | **0.673 ± 0.037** | **0.670 ± 0.038** |

Final pipeline: NLM denoising + multi-scale dense opponent-colour SIFT + contrast threshold,
Hellinger-normalised histograms with a 3-level spatial pyramid. CLAHE and RootSIFT were dropped.

Add-one ablation at K = 200 (ΔF1 against the baseline, corrected t-test p-value):

| component | ΔF1 | p |
|---|--:|--:|
| opponent colour SIFT | +0.049 | 0.32 |
| NLM denoising | +0.028 | 0.33 |
| contrast threshold | +0.017 | 0.65 |
| Hellinger norm | +0.006 | 0.91 |
| multi-scale | +0.004 | 0.93 |
| spatial pyramid | +0.003 | 0.91 |
| CLAHE | −0.020 | 0.54 |
| RootSIFT | −0.037 | 0.38 |
| **all kept together** | **+0.062** | 0.17 |

Findings:
* A larger vocabulary helps for both pipelines up to K = 400. The gain from 100 to 400 is small
  next to the std.
* Colour is the most useful single addition, which makes sense for pizza (red/yellow), steak
  (brown) and sushi (white/orange/green). Grayscale texture alone cannot separate them well.
* CLAHE and RootSIFT both strengthen weak gradients and **hurt** here. Denoising, which does
  the opposite, helped. With 300 photos that mostly show smooth surfaces, amplifying noise in
  flat regions adds more noise than signal to the histogram.
* No single component is significant on its own (p > 0.05 with the corrected test on 15
  folds). Together they give +0.06 F1 at K = 200 and +0.07 at K = 400.

### Assignment 2 – pre-trained CNN embeddings + Linear SVM (crop + flip TTA)

| model | pre-training | Accuracy | Precision | Recall | Macro F1 |
|---|---|---|---|---|---|
| resnet50.a1_in1k | IN-1K | 0.947 ± 0.023 | 0.951 ± 0.022 | 0.947 ± 0.022 | 0.947 ± 0.023 |
| efficientnet_b0.ra_in1k | IN-1K | 0.950 ± 0.017 | 0.953 ± 0.015 | 0.951 ± 0.017 | 0.950 ± 0.017 |
| densenet121.tv_in1k | IN-1K | 0.943 ± 0.023 | 0.947 ± 0.022 | 0.943 ± 0.023 | 0.943 ± 0.023 |
| convnext_tiny.fb_in22k_ft_in1k | IN-22K → 1K | 0.968 ± 0.019 | 0.969 ± 0.019 | 0.968 ± 0.019 | 0.968 ± 0.019 |
| **resnetv2_50x1_bit.goog_in21k** | IN-21K | **0.977 ± 0.015** | **0.977 ± 0.015** | **0.977 ± 0.015** | **0.977 ± 0.015** |

Macro F1 for each preprocessing variant:

| model | crop | crop+flip | full | full+flip |
|---|--:|--:|--:|--:|
| resnet50 | 0.946 | 0.947 | 0.937 | 0.938 |
| efficientnet_b0 | 0.949 | 0.950 | 0.945 | 0.942 |
| densenet121 | 0.937 | 0.943 | 0.953 | 0.948 |
| convnext_tiny | 0.966 | 0.968 | 0.968 | 0.970 |
| resnetv2_50x1_bit | 0.974 | 0.977 | 0.970 | 0.976 |

Findings:
* The models pre-trained on the larger ImageNet-21K/22K data are the best (BiT 0.977,
  ConvNeXt 0.968). BiT is significantly better than ResNet-50, EfficientNet-B0 and DenseNet-121
  (corrected t-test p = 0.026, 0.012 and 0.005), but not significantly better than ConvNeXt
  (p = 0.27). ConvNeXt is significantly better only than ResNet-50 (p = 0.038). The three
  ImageNet-1K CNNs do not differ significantly from each other (p > 0.5).
* Every CNN beats the best BoW model by about 0.27–0.31 F1 (p < 0.001).
* Flip TTA gives a small but consistent gain with the crop transform (all 5 models, +0.001 to
  +0.006). Crop and full-image resizing are within noise of each other.
* Almost all errors are steak ↔ sushi or pizza → sushi, mostly on images where the food is small
  or mixed with other dishes (see the negative rows of the example figures).

### Figures (`reports/figures`)

| file | content |
|---|---|
| `bow_vocab_sweep.png` | accuracy / F1 against K, baseline vs final |
| `bow_baseline_confusion.png`, `bow_final_confusion.png` | confusion matrices for every K |
| `bow_best_confusion.png`, `bow_best_examples.png` | best BoW model (final, K = 400) |
| `cnn_confusion.png` | confusion matrices of the 5 CNNs |
| `cnn_<model>_examples.png` | 10 positives and 10 negatives per class for each CNN |
| `cnn_tsne.png` | t-SNE of the 5 CNN feature spaces and the BoW vectors |

Tables are in `reports/tables`: `results.md`, `bow_ablation.csv`, `bow_vocab_sweep.csv`,
`cnn_all_variants.csv`, `cnn_main_results.csv`, `significance_pvalues.csv`.

How to run
----------

Requires [uv](https://docs.astral.sh/uv/). On an Intel Mac, PyTorch 2.2.2 is the last version
with wheels, so Python 3.12 and numpy < 2 are used.

```bash
make create_environment        # uv venv .venv --python 3.12
make requirements              # uv pip install -r requirements.txt
source .venv/bin/activate

make data                      # merge train/test -> data/processed/dataset.csv
make bow                       # assignment 1 (≈1 h on a laptop CPU)
make cnn                       # assignment 2 (downloads ~0.4 GB of weights)
make report                    # combined Word report
```

The combined report is `reports/Food_Classification_Report_BoVW_vs_CNN.docx`. It is generated by
`reports/build_report.py`, which reads all numbers from `reports/tables`, so it always matches the
last run.

The single steps can also be run on their own, e.g. `python -m src.models.train_bow sweep`.
Intermediate results are cached (`data/interim/sift`, `data/processed/cnn`, `models/`), so
plots can be regenerated without recomputing features.

Project Organization
------------

    ├── Makefile           <- make data / bow / cnn / all
    ├── README.md
    ├── requirements.txt   <- pinned versions for the uv environment
    ├── .venv/             <- uv virtual environment (not in git)
    ├── data
    │   ├── raw            <- original images (pizza_steak_sushi/{train,test}/<class>)
    │   ├── interim        <- cached dense SIFT descriptors
    │   └── processed      <- dataset.csv and cached CNN embeddings
    ├── models
    │   ├── bow            <- per-fold metrics and out-of-fold scores, assignment 1
    │   └── cnn            <- per-fold metrics and out-of-fold scores, assignment 2
    ├── reports
    │   ├── figures        <- confusion matrices, example grids, K sweep, t-SNE
    │   ├── tables         <- csv tables with all reported numbers
    │   └── logs           <- run logs
    └── src
        ├── config.py              <- paths, CV settings, model list
        ├── data/make_dataset.py   <- merge splits, duplicate check
        ├── features
        │   ├── preprocess.py      <- resize, CLAHE, denoising, opponent colour
        │   ├── dense_sift.py      <- dense multi-scale SIFT + cache
        │   ├── bow.py             <- vocabulary, RootSIFT, spatial pyramid, normalisation
        │   └── cnn_features.py    <- timm models, per-model transforms, flip TTA
        ├── models
        │   ├── evaluate.py        <- repeated stratified CV, nested C, corrected t-test
        │   ├── train_bow.py       <- assignment 1
        │   └── train_cnn.py       <- assignment 2
        └── visualization/visualize.py

References
----------

* Lowe, D. G. (2004). Distinctive image features from scale-invariant keypoints. IJCV.
* Csurka, G. et al. (2004). Visual categorization with bags of keypoints. ECCV Workshop.
* Lazebnik, S., Schmid, C., Ponce, J. (2006). Beyond bags of features: spatial pyramid matching. CVPR.
* Bosch, A., Zisserman, A., Muñoz, X. (2007). Image classification using random forests and ferns (PHOW). ICCV.
* van de Sande, K., Gevers, T., Snoek, C. (2010). Evaluating color descriptors for object and scene recognition. TPAMI.
* Perronnin, F., Sánchez, J., Mensink, T. (2010). Improving the Fisher kernel for large-scale image classification. ECCV.
* Arandjelović, R., Zisserman, A. (2012). Three things everyone should know to improve object retrieval. CVPR.
* Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. Graphics Gems IV.
* Buades, A., Coll, B., Morel, J.-M. (2005). A non-local algorithm for image denoising. CVPR.
* Razavian, A. S. et al. (2014). CNN features off-the-shelf: an astounding baseline for recognition. CVPR Workshops.
* Kolesnikov, A. et al. (2020). Big Transfer (BiT): general visual representation learning. ECCV.
* Bossard, L., Guillaumin, M., Van Gool, L. (2014). Food-101 – mining discriminative components with random forests. ECCV.
* Nadeau, C., Bengio, Y. (2003). Inference for the generalization error. Machine Learning.

--------

<p><small>Project based on the <a target="_blank" href="https://drivendata.github.io/cookiecutter-data-science/">cookiecutter data science project template</a>. #cookiecutterdatascience</small></p>
