# Parkinson's Disease Detection from Hand-Drawn Spirals & Meanders

> Fine-tuning three modern image backbones — **EfficientNetV2-S**,
> **ConvNeXt-Tiny**, and **DINOv2 ViT-S/14** — on the NewHandPD dataset with
> subject-stratified 5-fold cross-validation, test-time augmentation, and
> a logit-averaged ensemble. Explanations via **HiResCAM** for the CNNs and
> **Attention Rollout** for the ViT.

| Model               | OOF AUC | OOF Acc | OOF MCC | Brier |
|---------------------|:-------:|:-------:|:-------:|:-----:|
| EfficientNetV2-S    | 0.875   | 0.794   | 0.588   | 0.149 |
| DINOv2 ViT-S/14     | 0.916   | 0.845   | 0.697   | 0.120 |
| **ConvNeXt-Tiny**   | **0.936** | **0.875** | **0.750** | **0.097** |
| Ensemble (mean)     | 0.928   | 0.858   | 0.719   | 0.108 |

Bootstrap 95% CIs in **[REPORT.md](REPORT.md)**.

---

## Why this experiment?

Prior work on Parkinson's drawing classifiers often reports >99% accuracy — but
many of those splits mix drawings from the **same subject** across train and
test, so the model silently learns "whose hand is this?" rather than "is this
Parkinsonian?". This repo pins everything to **subject-stratified folds**
(`StratifiedGroupKFold(groups=subject_id)`), which is a much harder and far
more honest test. The numbers above are what the three best-in-class open
backbones actually achieve under that rule.

---

## 1. Pipeline overview

```mermaid
flowchart LR
  A["NewHandPD<br/>528 images · 66 subjects"] --> B["Subject-stratified<br/>5-fold CV"]
  B --> C1["Train fold k<br/>(EfficientNetV2-S)"]
  B --> C2["Train fold k<br/>(ConvNeXt-Tiny)"]
  B --> C3["Train fold k<br/>(DINOv2 ViT-S/14)"]
  C1 --> D1["5 checkpoints<br/>per model"]
  C2 --> D1
  C3 --> D1
  D1 --> E["5-view TTA<br/>per OOF image"]
  E --> F["Per-model OOF probs"]
  F --> G["Ensemble<br/>mean of 3 probs"]
  F --> H["Bootstrap CIs<br/>(subject-level)"]
  G --> H
  H --> I["REPORT.md<br/>metrics + plots"]
  D1 --> X["run_xai.py<br/>(HiResCAM + Rollout)"]
  X --> Y["outputs/xai/*.png"]
```

## 2. Subject-stratified cross-validation

The single most important design choice: each subject contributes multiple
drawings, and all of that subject's drawings must land in the **same** fold,
either training or validation. Without this the model will cheat by
recognising the person.

```mermaid
flowchart TB
  subgraph subjects[" 66 subjects · 528 drawings "]
    direction LR
    s1["S1 · HC"]
    s2["S2 · PD"]
    sN["… · S66"]
  end
  subjects --> SGK["StratifiedGroupKFold(n_splits=5)<br/>groups = subject_id"]
  SGK --> F1["Fold 1<br/>train ≈ 53 subj · val ≈ 13 subj"]
  SGK --> F2["Fold 2"]
  SGK --> F3["Fold 3"]
  SGK --> F4["Fold 4"]
  SGK --> F5["Fold 5"]
```

## 3. Per-fold training loop

Identical recipe across the three backbones — the only difference is the
backbone module itself.

```mermaid
flowchart LR
  img["Drawing · 224×224"] --> aug["Augment<br/>flip · rotate · ColorJitter · RandAugment"]
  aug --> bb["Backbone<br/>(EffNetV2-S · ConvNeXt-T · DINOv2)"]
  bb --> head["Linear head<br/>(2 classes)"]
  head --> loss["Label-smooth CE<br/>ε = 0.1"]
  loss --> opt["AdamW<br/>head 3e-4 · bb 3e-5<br/>cosine w/ 4-ep warmup"]
  opt --> ema["EMA · decay 0.9995"]
  ema --> val["Per-epoch val AUC"]
  val --> best["Best-val-AUC<br/>checkpoint"]
```

## 4. Inference & evaluation

```mermaid
flowchart LR
  ck["Best checkpoint<br/>per fold (EMA weights)"] --> tta["5-view TTA<br/>identity · hflip · vflip · hvflip · rot90"]
  tta --> p["Per-image prob"]
  p --> oof["Concatenate across folds<br/>→ 528 OOF probs per model"]
  oof --> ens["Ensemble<br/>mean of 3 models"]
  oof --> bt["Bootstrap CIs<br/>(subject-level, 2000 resamples)"]
  ens --> bt
  bt --> t["oof_metrics table<br/>+ reliability diagrams"]
```

---

## 5. Sample predictions & explanations

Each panel: original drawing · HiResCAM (EfficientNetV2-S) · HiResCAM
(ConvNeXt-Tiny) · Attention Rollout (DINOv2).

**Parkinson's subject (spiral, P10)**
![PD spiral](outputs/xai/mea1-P10_xai.png)

**Healthy subject (meander, H34)**
![HC meander 34](outputs/xai/mea1-H34_xai.png)

**Healthy subject (meander, H19)**
![HC meander 19](outputs/xai/mea4-H19_xai.png)

All three backbones focus on stroke geometry rather than paper texture, and
for PD drawings they collapse onto the tremor-induced micro-wiggles. The CNN
CAMs and the ViT rollout agree qualitatively — a useful sanity check on the
DINOv2 attention pipeline.

## 6. Calibration

![Reliability diagrams for 4 models](outputs/reliability_diagrams.png)

ConvNeXt-Tiny and the ensemble sit almost exactly on the diagonal;
EfficientNetV2-S is mildly over-confident, consistent with its higher Brier.

---

## 7. Quickstart

```bash
# 0.  Python 3.10+, CUDA / MPS / CPU all work
pip install -r requirements.txt           # torch, timm, pytorch-grad-cam, wandb, …

# 1.  W&B auth (once)
wandb login

# 2.  Full experiment — trains 15 models, evaluates OOF, writes plots
python experiment_run.py

# 3.  XAI only — uses the best-fold checkpoints in ./checkpoints/
#     NB: convnext_tiny_fold1.pth is NOT shipped in the repo (>100 MB);
#     run step 2 once so the CAM stack has all three models.
python run_xai.py                         # three random validation images
python run_xai.py path/to/drawing.png     # explicit image(s)
```

Key runtime knobs are all in the `CFG` dict at the top of
`experiment_run.py` (folds, epochs, batch size, LR, TTA count, bootstrap
samples, W&B project).

---

## 8. Repo layout

```
.
├── experiment_run.py                  # end-to-end training + OOF eval + XAI
├── run_xai.py                         # standalone XAI runner (no training)
├── Parkinsons_Detection_Experiment.ipynb  # same experiment as a notebook
├── REPORT.md                          # full metrics + bootstrap CIs + discussion
├── README.md                          # this file
├── checkpoints/                       # best fold per model (2 shipped)
│   ├── efficientnetv2s_fold1.pth          # ~78 MB
│   └── dinov2_fold4.pth                   # ~83 MB
│   # convnext_tiny_fold1.pth (~106 MB) omitted — over GitHub's 100 MB
│   # single-file limit.  Re-train with `python experiment_run.py` to recreate.
└── outputs/
    ├── reliability_diagrams.png
    └── xai/
        ├── mea1-P10_xai.png
        ├── mea1-H34_xai.png
        └── mea4-H19_xai.png
```

The raw datasets (`data/`), the `env/` virtualenv, and the W&B run cache
(`wandb/`) are **not** committed — see `.gitignore`.

---

## 9. Full results & discussion

The numbers in the headline table are the tip of the iceberg — per-fold
breakdowns, all seven metrics with their subject-level bootstrap CIs,
reliability analysis, XAI qualitative findings, limitations and next steps are
in **[REPORT.md](REPORT.md)**.

---

## 10. Acknowledgements & tooling

- **NewHandPD** dataset (Pereira et al.) — spirals and meanders.
- [`timm`](https://github.com/huggingface/pytorch-image-models) for all three
  backbones.
- [`pytorch-grad-cam`](https://github.com/jacobgil/pytorch-grad-cam) for
  HiResCAM.
- Attention Rollout follows Abnar & Zuidema (2020).
- [`torch-ema`](https://github.com/fadel/pytorch_ema) for EMA weight
  averaging.
- Experiment tracking with [Weights & Biases](https://wandb.ai/).
