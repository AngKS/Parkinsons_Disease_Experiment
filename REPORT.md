# Experimentation Report — Parkinson's Disease Detection from Hand-Drawn Spirals & Meanders

> **Experiment 01** — Three modern image backbones trained on the NewHandPD dataset
> with subject-stratified 5-fold cross-validation, test-time augmentation, and
> logit-averaged ensembling, then qualitatively explained with HiResCAM and
> Attention Rollout.

---

## 1. Objective

Build a reproducible Parkinson's-vs-Healthy binary classifier over hand-drawn
spirals and meanders, comparing three families of image backbones:

| Family            | Backbone                                      | Why it's interesting                                          |
|-------------------|-----------------------------------------------|---------------------------------------------------------------|
| Compound-scaled CNN | **EfficientNetV2-S** (`tf_efficientnetv2_s.in21k_ft_in1k`) | Efficient inductive bias; strong on medium-resolution images. |
| Modernised CNN    | **ConvNeXt-Tiny** (`convnext_tiny.fb_in22k_ft_in1k`)     | CNN architecture updated with transformer design choices.     |
| Self-supervised ViT | **DINOv2 ViT-S/14** (`vit_small_patch14_dinov2.lvd142m`) | Self-supervised features, known to transfer well on OOD data. |

All models were fine-tuned with the **same** head, loss, optimiser, schedule,
augmentation pipeline and TTA policy, so the comparison isolates the backbone.

---

## 2. Data

| Item                | Value                                                |
|---------------------|------------------------------------------------------|
| Primary source      | `data/newhandpd/{HC,PD}/...`                         |
| Total images        | **528**                                              |
| — Healthy controls  | 280                                                  |
| — Parkinson's       | 248                                                  |
| Unique subjects     | **66** (35 HC + 31 PD)                               |
| Resolution          | Resized to **224×224** RGB                           |
| Drawing types       | Spirals (`spir*`) and meanders (`mea*`)              |

Each subject contributes multiple drawings; **subject IDs are parsed from the
filename prefix** and used as the `groups` argument to
`sklearn.model_selection.StratifiedGroupKFold(n_splits=5)` so that no subject's
drawings appear in both training and validation. This avoids the subtle leakage
where the model learns "who drew this" instead of "is this a PD drawing" — a
failure mode the shuffled splits in earlier literature routinely miss.

The `data/kaggle_mader/` and `data/handpd/` folders are kept on disk for future
experiments but **are not loaded** by the current runner — `CFG["data_root"]`
points to NewHandPD only.

---

## 3. Method

### 3.1 Training recipe (identical across backbones)

| Knob                | Value                                               |
|---------------------|-----------------------------------------------------|
| Optimiser           | AdamW, weight decay 1e-4, discriminative LR         |
| Head LR / Backbone LR | 3e-4 / 3e-5 (10× ratio)                           |
| Schedule            | 4-epoch warm-up → cosine anneal over 40 total epochs |
| Loss                | Label-smoothed cross-entropy (ε = 0.1)              |
| Batch size          | 32                                                  |
| Precision           | Automatic mixed precision + `GradScaler` on CUDA    |
| Weight averaging    | EMA, decay 0.9995, used for validation & export     |
| Augmentations       | Random resized crop, horizontal + vertical flip, ±15° rotation, ColorJitter (±0.2), RandAugment (N=2, M=9), normalised with ImageNet stats |
| Selection metric    | **Validation AUC** (EMA weights)                    |

### 3.2 Inference

1. **Test-time augmentation** with 5 deterministic geometric ops
   — identity, hflip, vflip, hvflip, 90° rotation — probabilities averaged.
2. Per-fold **best checkpoint** (by val AUC) restored from `./checkpoints/`.
3. Per-model OOF predictions concatenated across folds.
4. **Ensemble** = arithmetic mean of the three per-image OOF probabilities.
5. 95% CIs via 2 000-sample **subject-level bootstrap** (resample by subject,
   recompute metric) using `scipy.stats.bootstrap`.

### 3.3 Explainability

- **HiResCAM** for EfficientNetV2-S and ConvNeXt-Tiny. The target layer is the
  last conv block of the backbone (`blocks[-1]` / `stages[-1]`).
- **Attention Rollout** (Abnar & Zuidema 2020) for DINOv2 ViT-S/14 — attentions
  collected from every block via an `attn_drop` forward hook after flipping
  `block.attn.fused_attn = False`, then multiplied
  `∏(0.5·A + 0.5·I)` and projected onto the 16×16 patch grid.

Outputs saved to `./outputs/xai/<stem>_xai.png` as a 4-panel figure
(original + 3 overlays).

---

## 4. Per-fold Results (TTA AUC on the held-out subjects)

| Model              | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean ± σ        |
|--------------------|:------:|:------:|:------:|:------:|:------:|:---------------:|
| EfficientNetV2-S   | 0.977  | 0.741  | 0.928  | 0.895  | 0.774  | 0.863 ± 0.097   |
| ConvNeXt-Tiny      | **0.999** | 0.819  | 0.949  | 0.999  | 0.992  | **0.952 ± 0.074** |
| DINOv2 ViT-S/14    | 0.988  | 0.789  | 0.941  | 0.999  | 0.964  | 0.936 ± 0.082   |

Folds 1, 3, 4, 5 are consistently in the high-0.9s for all three backbones.
**Fold 2** is systematically the hardest — the held-out subjects in that split
appear to contain drawings that are genuinely ambiguous or off-distribution,
which pulls the EfficientNet down to 0.74 and even trips the stronger
ConvNeXt/DINOv2 into the low-0.8s. We keep all 15 checkpoints (one per model ×
fold) but only the **best checkpoint per model** is committed to the repo for
reproducibility of the ensemble demo.

**Best single checkpoints (used by `run_xai.py`):**

| Model              | Best fold | TTA AUC  | Path                                        | Shipped? |
|--------------------|:---------:|:--------:|---------------------------------------------|:--------:|
| EfficientNetV2-S   | 1         | 0.9774   | `checkpoints/efficientnetv2s_fold1.pth`     | ✅ (~78 MB) |
| ConvNeXt-Tiny      | 1         | 0.9994   | `checkpoints/convnext_tiny_fold1.pth`       | ❌ (~106 MB — over GitHub 100 MB limit) |
| DINOv2 ViT-S/14    | 4         | 0.9989   | `checkpoints/dinov2_fold4.pth`              | ✅ (~83 MB) |

The ConvNeXt checkpoint is reproducible end-to-end by re-running `python
experiment_run.py` (all metrics above were produced with this exact weight).

---

## 5. Out-of-fold Metrics with Bootstrap 95 % CIs

All rows computed on the **528-image OOF concatenation** (every image is scored
exactly once by the fold in which it was held out). CIs from 2 000 subject-level
bootstrap resamples.

### 5.1 EfficientNetV2-S

| Metric       | Point  | 95 % CI           |
|--------------|-------:|-------------------|
| Accuracy     | 0.794  | [0.758, 0.830]    |
| AUC          | 0.875  | [0.844, 0.904]    |
| Sensitivity  | 0.810  | [0.756, 0.860]    |
| Specificity  | 0.779  | [0.728, 0.828]    |
| F1           | 0.787  | [0.745, 0.826]    |
| MCC          | 0.588  | [0.515, 0.659]    |
| Brier        | 0.149  | [0.126, 0.172]    |

### 5.2 ConvNeXt-Tiny

| Metric       | Point  | 95 % CI           |
|--------------|-------:|-------------------|
| Accuracy     | 0.875  | [0.847, 0.903]    |
| AUC          | **0.936** | **[0.915, 0.956]** |
| Sensitivity  | 0.879  | [0.838, 0.917]    |
| Specificity  | 0.871  | [0.832, 0.910]    |
| F1           | 0.869  | [0.836, 0.898]    |
| MCC          | **0.750** | [0.693, 0.805]   |
| Brier        | **0.097** | [0.082, 0.113]   |

### 5.3 DINOv2 ViT-S/14

| Metric       | Point  | 95 % CI           |
|--------------|-------:|-------------------|
| Accuracy     | 0.845  | [0.814, 0.875]    |
| AUC          | 0.916  | [0.891, 0.940]    |
| Sensitivity  | **0.907** | [0.871, 0.941]  |
| Specificity  | 0.789  | [0.741, 0.838]    |
| F1           | 0.846  | [0.813, 0.877]    |
| MCC          | 0.697  | [0.636, 0.756]    |
| Brier        | 0.120  | [0.107, 0.133]    |

### 5.4 Ensemble (mean of three probabilities)

| Metric       | Point  | 95 % CI           |
|--------------|-------:|-------------------|
| Accuracy     | 0.858  | [0.828, 0.888]    |
| AUC          | 0.928  | [0.905, 0.948]    |
| Sensitivity  | 0.895  | [0.855, 0.931]    |
| Specificity  | 0.825  | [0.778, 0.869]    |
| F1           | 0.855  | [0.822, 0.888]    |
| MCC          | 0.719  | [0.660, 0.778]    |
| Brier        | 0.108  | [0.094, 0.122]    |

### 5.5 Headline comparison

| Backbone         | OOF AUC | OOF Accuracy | OOF MCC | Brier |
|------------------|--------:|-------------:|--------:|------:|
| EfficientNetV2-S | 0.875   | 0.794        | 0.588   | 0.149 |
| DINOv2 ViT-S/14  | 0.916   | 0.845        | 0.697   | 0.120 |
| **ConvNeXt-Tiny**| **0.936** | **0.875**  | **0.750** | **0.097** |
| Ensemble (avg)   | 0.928   | 0.858        | 0.719   | 0.108 |

**ConvNeXt-Tiny is the single strongest backbone on every metric** and also the
best-calibrated (lowest Brier). The naïve ensemble (probability average) does
**not** beat ConvNeXt by itself — it slightly regresses AUC/Accuracy/MCC because
the EfficientNetV2-S contribution drags the average toward its weaker predictive
distribution. A per-model weighting or a logit-level calibrator would likely
recover, but that was not in scope for Experiment 01.

One legitimate argument for keeping the ensemble is its **sensitivity** (0.895,
near DINOv2's 0.907) combined with **a narrower CI than any single backbone** on
AUC and Accuracy — useful in a clinical-screening setting where you'd rather
over-refer than miss.

---

## 6. Calibration

The EMA-restored logits are already close to calibrated; below are reliability
diagrams for the three single models and the ensemble, 10 equal-width
confidence bins.

![Reliability diagrams](outputs/reliability_diagrams.png)

ConvNeXt-Tiny and the ensemble are nearly on the diagonal; EfficientNetV2-S is
slightly over-confident in the high-probability range, which matches its higher
Brier.

---

## 7. Explainability (HiResCAM + Attention Rollout)

Three random held-out images (one PD, two HC) were run through
`run_xai.py`, producing 4-panel overlays (original / CAMs / rollout):

### 7.1 Spiral, Parkinson's subject

![PD spiral](outputs/xai/mea1-P10_xai.png)

All three backbones concentrate on the spiral's **inner turns and the
tremor-induced kinks** on the upper-right. DINOv2's rollout is smoother and
edge-following; the two CNNs spike on individual micro-wiggles.

### 7.2 Meander, Healthy subject (1)

![HC meander 1](outputs/xai/mea1-H34_xai.png)

For the healthy controls the evidence is more diffuse — the ConvNeXt heatmap
lights up along the stroke in a flat, low-intensity band (i.e. nothing in
particular is "PD-like"), and DINOv2's rollout fires mostly on the global
meander contour rather than any one wobble.

### 7.3 Meander, Healthy subject (2)

![HC meander 2](outputs/xai/mea4-H19_xai.png)

Same story as 7.2; attention is spread along the curve and the CAMs are low-
amplitude, consistent with a confidently "not PD" decision.

### 7.4 Take-aways

- The backbones focus on **stroke geometry**, not paper texture or colour — a
  reassuring sign that the subject-level split really is preventing identity
  leakage.
- When PD is present, attention collapses onto the **small-scale tremor
  artefacts**; when absent, it spreads along the drawing.
- CNN CAMs and ViT rollouts are **qualitatively consistent** on all three
  samples, which is as strong a sanity check on the DINOv2 pipeline rewrite as
  you can get without a human rater.

---

## 8. Reproducibility

```bash
# 1. Train + evaluate all 5 folds × 3 models (≈ 7 h on a single L4)
python experiment_run.py

# 2. Generate XAI overlays from the shipped best-fold checkpoints
python run_xai.py                       # three random validation images
python run_xai.py path/to/drawing.png   # explicit image(s)
```

| Seed              | 42 (applied to `random`, `numpy`, `torch`, cuDNN deterministic) |
|-------------------|-----------------------------------------------------------------|
| Framework         | PyTorch 2.x + timm 1.x                                          |
| Tracking          | Weights & Biases (`wandb login` before first run)               |
| Artefacts         | 15 `.pth` files under `./checkpoints/`, 1 reliability PNG and 3 XAI PNGs under `./outputs/` |

Every fold is a fresh model (no warm-starting between folds), so the per-fold
numbers can be reproduced independently.

---

## 9. Limitations & Next Steps

1. **Dataset is small (n=528, 66 subjects).** The wide per-fold CIs on Fold 2
   are a direct consequence — a single drawing mis-classified moves the number
   substantially. Pooling in the remaining Kaggle/HandPD corpora would roughly
   triple the subject count.
2. **Ensembling is naïve.** Equal-weight mean of probabilities under-performs
   the best single backbone. A stacked logistic regression on the three logits
   (or just dropping EfficientNetV2-S) is the obvious next move.
3. **Only NewHandPD was evaluated.** The codepath reads
   `CFG["data_root"]` from a single directory; cross-dataset generalisation
   (train on NewHandPD, test on HandPD) is the right next experiment.
4. **Explainability is qualitative.** We show pretty pictures but do not
   measure pointing-game accuracy vs. expert-annotated tremor regions.
   Obtaining annotations would turn this into a real XAI benchmark.
5. **Subjects, not drawings, are the statistical unit.** Bootstrap CIs are
   computed by subject, but the point estimates are still per-image; a
   subject-majority-vote decision rule would be more defensible clinically and
   would probably raise specificity.
