# %%
# Imports
import os, random, time, warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
import timm

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score,
    matthews_corrcoef, confusion_matrix
)
from sklearn.calibration import calibration_curve
from scipy.stats import bootstrap as scipy_bootstrap

from torch_ema import ExponentialMovingAverage
from pytorch_grad_cam import HiResCAM, GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

import wandb

# Authenticate with W&B: set WANDB_API_KEY in the environment or run `wandb login`
# before invoking this script.  `wandb.login()` picks up the key automatically
# and silently no-ops if you've already logged in.
wandb.login()
warnings.filterwarnings("ignore")


# %%
# Reproducibility Configs

SEED = 42

def seed_everything(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # deterministic cuDNN — slightly slower but identical results across runs
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything()

# %%
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")
print(f"Using Device: {DEVICE}")

# %%
CFG = dict(
    data_root = "./data/newhandpd",
    img_size = 224,
    num_classes = 2, # 0: Healthy, 1: Parkinson's Disease
    # Training Configs
    n_folds = 5,
    epochs = 40,
    batch_size = 32,
    lr = 3e-4,
    weight_decay = 1e-4,
    warmup_epochs = 4,
    label_smooth = 0.1,
    ema_decay = 0.9995,
    # inference configs
    tta_n = 5, # test-time augmentation flips
    bootstrap_n = 2000, # CI Resmaples
    # W&B experiment tracking
    wandb_enabled = True,
    wandb_project = "Parkinson's Disease Detection",
)


# %%
# ── W&B (Weights & Biases) experiment tracking helpers ─────────────────
#
# One wandb run per (model_name, fold) — 15 train runs in total — plus one
# final "ensemble_eval" run that aggregates OOF metrics, plots, XAI overlays,
# and uploads the best-fold checkpoint per model as a versioned artifact.
# All runs share a single `group` so the wandb UI can compare them side-by-side.

WANDB_PROJECT = CFG["wandb_project"]
WANDB_GROUP   = f"exp01-{int(time.time())}"   # one group across all runs in this session

def wandb_init_train_run(model_name: str, fold: int, cfg: dict, fold_meta: dict):
    """Open a wandb run for one (model_name, fold). Returns the run, or None if disabled."""
    if not cfg.get("wandb_enabled", False):
        return None
    run = wandb.init(
        entity="angks",
        project   = WANDB_PROJECT,
        group     = WANDB_GROUP,
        job_type  = "train",
        name      = f"{model_name}_fold{fold}",
        tags      = [model_name, f"fold{fold}", "exp01"],
        config    = {**cfg, "model_name": model_name, "fold": fold,
                     "seed": SEED, **fold_meta},
        reinit    = "finish_previous",
        save_code = True,
    )
    run.define_metric("epoch")
    run.define_metric("train/*", step_metric="epoch")
    run.define_metric("val/*",   step_metric="epoch")
    run.define_metric("lr/*",    step_metric="epoch")
    run.define_metric("val/auc",  summary="max", goal="maximize")
    run.define_metric("val/loss", summary="min", goal="minimize")
    return run


def wandb_init_eval_run(cfg: dict):
    """Open the final ensemble/eval wandb run that aggregates OOF metrics."""
    if not cfg.get("wandb_enabled", False):
        return None
    return wandb.init(
        project   = WANDB_PROJECT,
        group     = WANDB_GROUP,
        job_type  = "eval",
        name      = "ensemble_eval",
        tags      = ["ensemble", "eval", "exp01"],
        config    = {**cfg, "seed": SEED},
        reinit    = "finish_previous",
        save_code = True,
    )


# %%
import re

class HandPDDataset(Dataset):
    """
    Generic loader for PD-drawing raster datasets used in Experiment 01.

    Supported layouts (auto-detected from `root`):
      1. <root>/HC/*.{jpg,png}  + <root>/PD/*.{jpg,png}
         → NewHandPD, HandPD (after staging).
      2. <root>/{spiral,wave}/{training,testing}/{healthy,parkinson}/*.png
         → Kaggle Mader (canonical kmader split kept intact).

    Subject-ID extraction (critical for subject-stratified CV):
      NewHandPD : sp1-H26.jpg    → H26
                  mea3-P12.jpg   → P12
                  circA-P7.jpg   → P7
      HandPD    : 0044-3.jpg     → 0044
      Mader     : V01HE02.png    → HC_V01   (H* codes = healthy)
                  V01PE03.png    → PD_V01   (P* codes = patient)
                   (V-ids overlap across HC/PD in Mader; the class prefix
                    keeps them globally unique for subject-stratified CV.)

    Returns (image_tensor, label, subject_id, path).
    """

    _RE_NEWHANDPD = re.compile(r"^(?:sp|me|mea|circ\w*?)\d*-([HP]\d+)$", re.IGNORECASE)
    _RE_HANDPD    = re.compile(r"^(\d{3,5})-\d+$")
    _RE_MADER     = re.compile(r"^(V\d+)([HP])[EO]\d+$", re.IGNORECASE)

    def __init__(self, root: str, transform=None):
        self.root = Path(root)
        self.transform = transform
        self.samples = []

        # ── Layout 1: flat HC / PD subfolders ────────────────────────────
        if (self.root / "HC").is_dir() and (self.root / "PD").is_dir():
            for cls_name, cls_idx in [("HC", 0), ("PD", 1)]:
                folder = self.root / cls_name
                for img_path in sorted(list(folder.glob("*.jpg")) + list(folder.glob("*.png"))):
                    self.samples.append(
                        (str(img_path), cls_idx, self._subject_id(img_path))
                    )

        # ── Layout 2: Kaggle Mader (healthy / parkinson leaf dirs) ────────
        else:
            class_map = {"healthy": 0, "parkinson": 1}
            for img_path in sorted(list(self.root.rglob("*.png")) + list(self.root.rglob("*.jpg"))):
                parent = img_path.parent.name.lower()
                if parent in class_map:
                    self.samples.append(
                        (str(img_path), class_map[parent], self._subject_id(img_path))
                    )

        if not self.samples:
            raise RuntimeError(f"No images found under {self.root}")

        n_pd = sum(1 for _, lab, _ in self.samples if lab == 1)
        n_subjects = len({s for _, _, s in self.samples})
        print(
            f"[HandPDDataset] {self.root}: {len(self.samples)} images "
            f"({len(self.samples) - n_pd} HC + {n_pd} PD) across {n_subjects} subjects"
        )

    @classmethod
    def _subject_id(cls, path: Path) -> str:
        stem = path.stem
        if (m := cls._RE_NEWHANDPD.match(stem)):
            return m.group(1).upper()
        if (m := cls._RE_HANDPD.match(stem)):
            return m.group(1)
        if (m := cls._RE_MADER.match(stem)):
            prefix = "HC" if m.group(2).upper() == "H" else "PD"
            return f"{prefix}_{m.group(1).upper()}"
        # Fallback: full stem — if this triggers, subject-stratified CV
        # silently degrades to image-split. Add a regex above.
        return stem

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, subject = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label, subject, path


# %%
# Data Transformation Pipeline

def build_transforms(split: str, img_size: int = 224):
    """
    TRAIN:
    > TrivialAugmentWide - sample from large augmentation space; empirically outperforms RandAugment/AutoAugment on small binary medical datasets
    > RandomHorizontalFlips - spirals are not chiralty-sensitive
    > RandomRotation(±15°) - small; spirals ARE orientation-sensitive so we keep rotation mild
    > RandomErasing(p=0.3) - occludes random patches, act as regulariser
    > No MixUp/CutMix - both can hurt small binary datasets

    VAL/TTA:
    > Deterministic resize + centre crop + normalize only
    > TTA is handled separately
    """

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    if split == "train":
        return transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.CenterCrop(img_size),
            transforms.TrivialAugmentWide(),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(degrees=15),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            transforms.RandomErasing(p=0.3, scale=(0.02, 0.15))
        ])

    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])

# %%
def build_tta_transform(img_size: int = 224, op: str = "identity"):
    """
    Single deterministic TTA variant.

    Supported ops:
        identity : resize only
        hflip    : horizontal mirror
        vflip    : vertical mirror
        hvflip   : horizontal + vertical (equivalent to 180° rotation)
        rotate   : small ±10° rotation (fill with white to match paper)
    """
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    geom = [transforms.Resize((img_size, img_size))]
    if op == "hflip":
        geom.append(transforms.RandomHorizontalFlip(p=1.0))
    elif op == "vflip":
        geom.append(transforms.RandomVerticalFlip(p=1.0))
    elif op == "hvflip":
        geom.append(transforms.RandomHorizontalFlip(p=1.0))
        geom.append(transforms.RandomVerticalFlip(p=1.0))
    elif op == "rotate":
        geom.append(transforms.RandomRotation(degrees=(10, 10), fill=255))
    elif op != "identity":
        raise ValueError(f"Unknown TTA op: {op}")

    return transforms.Compose(geom + [transforms.ToTensor(), transforms.Normalize(mean, std)])

# %%
# EfficientNetV2-S Model

def build_efficientnetv2s(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """
    EfficientNetV2 with custom binary head

    Architectural Changes:
    - Dropout raised to 0.35
    - BatchNorm eps changed from 1e-3 to 1e-5
    """

    model = timm.create_model(
        "tf_efficientnetv2_s.in21k_ft_in1k",
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=0.35, # classifier dropout
        drop_path_rate=0.2 # stochastic depth on MBConv blocks
    )
    return model

# %%
def get_efficientnetv2s_cam_layer(model: nn.Module):
    """
    return the last convolutional block for HiResCAM for XAI
    """
    return [model.blocks[-1][-1]]

# %%
# ConvNeXt-Tiny Model
def build_convnext_tiny(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """
    ConvNeXt-Tiny from timm, ImageNet-22k → ImageNet-1k weights.

    The 22k pretrained checkpoint ("in22k_ft_in1k") is specifically chosen
    because it improves generalisation to out-of-domain images such as
    medical drawings vs. the standard in1k weights.
    """

    model = timm.create_model(
        "convnext_tiny.fb_in22k_ft_in1k",
        pretrained=pretrained,
        num_classes=num_classes,
        drop_path_rate=0.2 # stochastic depth regularisation
    )

    return model

# %%
def get_convnext_cam_layer(model: nn.Module):
    """ Returns the final ConvNeXt block for HiResCAM"""
    return [model.stages[-1].blocks[-1]]

# %%
# DINOv2 ViT-S/14 (frozen) + MLP head

class DINOv2head(nn.Module):
    """
    Frozen DINOv2 ViT-S/14 backbone + trainable MLP classifier.

    Architecture (trainable part only):
        LayerNorm(384) → Linear(384→256) → GELU → Dropout(0.3)
        → Linear(256→num_classes)

    The LayerNorm before the linear layers is crucial when the backbone is
    frozen: it re-centres and re-scales the fixed feature distribution to
    match the random initialisation of the linear weights, dramatically
    speeding up convergence.

    Parameters
    ----------
    embed_dim   : int  feature dimension from DINOv2 ViT-S = 384
    hidden_dim  : int  intermediate MLP width (256 is enough for 2-class)
    num_classes : int  2 for binary PD/HC
    dropout     : float  applied between the two linear layers

    Note: attention weights for rollout are captured ad-hoc at inference
    time by `attention_rollout()` (see later cell) via forward hooks —
    NOT stored on the module — so training does not accumulate memory.
    """

    def __init__(self, embed_dim: int = 384, hidden_dim: int = 256,
                 num_classes: int = 2, dropout: float = 0.3,
                 img_size: int = 224):
        super().__init__()
        # Loaded via timm to sidestep torch.hub's GitHub API rate-limit path
        # (HTTP 403 → KeyError in hub's error handler). Same LVD-142M weights.
        self.backbone = timm.create_model(
            "vit_small_patch14_dinov2.lvd142m",
            pretrained=True,
            num_classes=0,
            img_size=img_size,
        )
        for param in self.backbone.parameters():
            param.requires_grad = False

        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, 224, 224) → logits (B, num_classes)."""
        feats = self.backbone.forward_features(x)  # (B, 1+256, 384)
        cls_token = feats[:, 0]                    # (B, 384)
        return self.head(cls_token)

    @torch.no_grad()
    def get_patch_features(self, x: torch.Tensor) -> torch.Tensor:
        """Returns all 256 patch tokens for attention rollout."""
        feats = self.backbone.forward_features(x)  # (B, 1+256, 384)
        return feats[:, 1:]                        # (B, 256, 384)


# %%
# LOSS - Label Smoothing Cross-Entropy

class LabelSmoothingCE(nn.Module):
    def __init__(self, smoothing: float=0.1, num_classes: int=2):
        super().__init__()
        self.smoothing = smoothing
        self.num_classes = num_classes

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        smooth_targets = torch.full_like(
            log_probs, self.smoothing/(self.num_classes -1)
        )
        smooth_targets.scatter_(
            1, targets.unsqueeze(1),
            1.0 - self.smoothing
        )

        return -(smooth_targets * log_probs).sum(dim=-1).mean()

# %%
# Learning Rate Schedule - Cosine with Linear Warmup

def build_scheduler(optimizer, epochs: int, warmup_epochs: int):
    from torch.optim.lr_scheduler import (LinearLR, CosineAnnealingLR, SequentialLR)

    warmup = LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=warmup_epochs
    )

    cosine = CosineAnnealingLR(
        optimizer,
        T_max = epochs - warmup_epochs,
        eta_min=1e-7
    )

    return SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_epochs]
    )

# %%
# Subject-Stratifed 5-fold CV Splitter

def get_subject_stratified_splits(dataset: HandPDDataset, n_folds: int = 5):
    """
    WHY SUBJECT-STRATIFIED CV IS NON-NEGOTIABLE:
    The Mader Kaggle split (the most-used spiral benchmark) places drawings from
    the same subject in BOTH train and test folds when image-level splitting is
    applied. Because the model can recognise the unique penmanship style of an
    individual, it effectively memorises subject identity rather than learning
    pathological features.

    Subject-stratified splitting ensures:
        1. Every image from subject X appears in exactly one fold.
        2. The model has never seen that subject's handwriting at test time.
        3. Reported accuracy reflects genuine generalisation to new patients.

    Implementation uses StratifiedGroupKFold (sklearn):
        - `groups`  = subject_id  (no subject crosses folds)
        - `y`       = label       (stratified = each fold has ~50% PD/HC)

    Returns list of (train_indices, val_indices) tuples.
    No subject's images appear in both train and val within any fold.
    """

    labels   = np.array([s[1] for s in dataset.samples])
    subjects = np.array([s[2] for s in dataset.samples])

    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    return list(sgkf.split(np.arange(len(dataset)), y=labels, groups=subjects))


# %%
# Train/Evaluation Loop

def train_one_epoch(model, loader, optimizer, criterion, ema, scaler, device):
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0

    for imgs, labels, _, _ in tqdm(loader, desc=" train", leave=False):
        imgs, labels, = imgs.to(device), labels.to(device)
        optimizer.zero_grad()

        # Mixed-precision forward (AMP) - halves VRAM, speed up -30% on T4
        with torch.cuda.amp.autocast():
            logits = model(imgs)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # gradient-clipping
        scaler.step(optimizer)
        scaler.update()

        # Update EMA shadow weights
        ema.update()

        total_loss += loss.item() * imgs.size(0)
        preds = logits.argmax(1)
        total_correct += (preds == labels).sum().item()
        total_samples += imgs.size(0)

    return total_loss / total_samples, total_correct / total_samples

# %%
# Evaluate Epoch

@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    all_labels, all_probs = [], []
    total_loss, total_samples = 0.0, 0

    for imgs, labels, _, _ in tqdm(loader, desc=" val ", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss = criterion(logits, labels)
        probs = F.softmax(logits, dim=-1)[:, 1] # P(PD)

        total_loss    += loss.item() * imgs.size(0)
        total_samples += imgs.size(0)
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    avg_loss = total_loss / total_samples
    return avg_loss, np.array(all_labels), np.array(all_probs)

# %%
# Test-time Augmentation

@torch.no_grad()
def tta_predict(model, paths, base_transform, tta_n: int, device):
    """
    Test-Time Augmentation — average predictions over up to 5 deterministic
    transform variants: identity, hflip, vflip, hvflip, rotate.

    These are deterministic, not random — every image gets the exact same
    variants, so results are reproducible without setting seeds.

    `tta_n` selects the first N ops from the canonical list, so tta_n=1
    degrades to plain evaluation (identity only).

    Typical gain: +1 to +3 pp AUC with zero additional training cost.
    """
    ops = ["identity", "hflip", "vflip", "hvflip", "rotate"][:tta_n]

    probs_accumulator = []
    for op in ops:
        tfm = build_tta_transform(CFG["img_size"], op=op)
        batch_probs = []
        for p in paths:
            img = Image.open(p).convert("RGB")
            tensor = tfm(img).unsqueeze(0).to(device)
            logits = model(tensor)
            prob = F.softmax(logits, dim=-1)[0, 1].item()
            batch_probs.append(prob)
        probs_accumulator.append(batch_probs)

    # Average across TTA variants
    return np.mean(probs_accumulator, axis=0)


# %%
# Full Training Pipeline - ALL FOLDS

def train_model(
    model_name: str,
    dataset: HandPDDataset,
    splits,
    cfg: dict,
    device,
    save_dir: str = "./checkpoints",
):
    """
    Run k-fold subject-stratified CV for one model variant, with W&B logging.

    A new wandb run is opened per fold (`group=WANDB_GROUP`,
    `job_type="train"`, `name="{model_name}_fold{N}"`). Per-epoch metrics
    (train/val loss, val AUC, learning rates, epoch time) stream to wandb;
    summary scalars (best_val_auc, best_epoch, tta_auc) are set on the run.

    Returns
    -------
    fold_results : list of dicts  (one per fold)
    oof_labels   : np.array  out-of-fold true labels (all folds concatenated)
    oof_probs    : np.array  out-of-fold predicted P(PD) (all folds concatenated)
    """

    os.makedirs(save_dir, exist_ok=True)
    criterion = LabelSmoothingCE(cfg["label_smooth"], cfg["num_classes"])
    fold_results, oof_labels, oof_probs = [], [], []

    # Build transform-specific datasets once — Subset indexes line up because
    # both copies list samples in the same sorted order.
    train_ds_full = HandPDDataset(cfg["data_root"], build_transforms("train"))
    val_ds_full   = HandPDDataset(cfg["data_root"], build_transforms("val"))

    for fold, (train_idx, val_idx) in enumerate(splits):
        print(f"\n  ── FOLD {fold+1}/{cfg['n_folds']}  ({model_name}) ──")

        # Fold metadata (logged in wandb config for filtering)
        train_lab_arr = np.array([dataset.samples[i][1] for i in train_idx])
        val_lab_arr   = np.array([dataset.samples[i][1] for i in val_idx])
        fold_meta = {
            "n_train_samples":  int(len(train_idx)),
            "n_val_samples":    int(len(val_idx)),
            "n_train_subjects": len({dataset.samples[i][2] for i in train_idx}),
            "n_val_subjects":   len({dataset.samples[i][2] for i in val_idx}),
            "train_pd_ratio":   float(train_lab_arr.mean()),
            "val_pd_ratio":     float(val_lab_arr.mean()),
        }

        run = wandb_init_train_run(model_name, fold + 1, cfg, fold_meta)

        try:
            # ── Model ────────────────────────────────────────────────────
            if model_name == "efficientnetv2s":
                model = build_efficientnetv2s(cfg["num_classes"]).to(device)
            elif model_name == "convnext_tiny":
                model = build_convnext_tiny(cfg["num_classes"]).to(device)
            elif model_name == "dinov2":
                model = DINOv2head(num_classes=cfg["num_classes"]).to(device)
            else:
                raise ValueError(f"Unknown model: {model_name}")

            # ── Differential LR param groups ─────────────────────────────
            if model_name == "dinov2":
                params = [{"params": model.head.parameters(), "lr": cfg["lr"]}]
                lr_group_names = ["head"]
            else:
                backbone_params = [
                    p for n, p in model.named_parameters()
                    if not n.startswith("classifier") and not n.startswith("head")
                ]
                head_params = [
                    p for n, p in model.named_parameters()
                    if n.startswith("classifier") or n.startswith("head")
                ]
                params = [
                    {"params": backbone_params, "lr": cfg["lr"] * 0.1},
                    {"params": head_params,     "lr": cfg["lr"]},
                ]
                lr_group_names = ["backbone", "head"]

            optimizer = torch.optim.AdamW(params, weight_decay=cfg["weight_decay"])
            scheduler = build_scheduler(optimizer, cfg["epochs"], cfg["warmup_epochs"])
            ema       = ExponentialMovingAverage(model.parameters(), decay=cfg["ema_decay"])
            scaler    = torch.cuda.amp.GradScaler()

            # ── Data loaders ─────────────────────────────────────────────
            train_loader = DataLoader(
                Subset(train_ds_full, train_idx),
                batch_size=cfg["batch_size"], shuffle=True,
                num_workers=0, pin_memory=True,
            )
            val_loader = DataLoader(
                Subset(val_ds_full, val_idx),
                batch_size=cfg["batch_size"], shuffle=False,
                num_workers=0, pin_memory=True,
            )

            best_auc   = 0.0
            best_epoch = 0
            best_path  = f"{save_dir}/{model_name}_fold{fold+1}.pth"

            # ── Train epochs ─────────────────────────────────────────────
            for epoch in range(1, cfg["epochs"] + 1):
                t0 = time.time()
                train_loss, train_acc = train_one_epoch(
                    model, train_loader, optimizer, criterion, ema, scaler, device
                )
                scheduler.step()

                with ema.average_parameters():
                    val_loss, y_true, y_prob = eval_epoch(model, val_loader, criterion, device)

                auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5
                epoch_time = time.time() - t0

                if run is not None:
                    lr_log = {f"lr/{name}": pg["lr"]
                              for name, pg in zip(lr_group_names, optimizer.param_groups)}
                    run.log({
                        "epoch":          epoch,
                        "train/loss":     train_loss,
                        "train/acc":      train_acc,
                        "val/loss":       val_loss,
                        "val/auc":        auc,
                        "epoch_time_sec": epoch_time,
                        **lr_log,
                    })

                if epoch % 2 == 0:
                    print(
                        f"    Ep {epoch:02d}  "
                        f"train_loss={train_loss:.4f}  train_acc={train_acc:.3f}  "
                        f"val_loss={val_loss:.4f}  val_auc={auc:.3f}"
                    )
                if auc > best_auc:
                    best_auc   = auc
                    best_epoch = epoch
                    with ema.average_parameters():
                        torch.save(model.state_dict(), best_path)

            # ── TTA predictions on validation fold ───────────────────────
            model.load_state_dict(torch.load(best_path, map_location=device))
            val_paths  = [dataset.samples[i][0] for i in val_idx]
            val_labels = [dataset.samples[i][1] for i in val_idx]
            tta_probs  = tta_predict(model, val_paths, build_transforms("val"), cfg["tta_n"], device)

            oof_labels.extend(val_labels)
            oof_probs.extend(tta_probs)

            fold_auc = roc_auc_score(val_labels, tta_probs)
            fold_results.append({"fold": fold + 1, "auc": fold_auc, "best_path": best_path})
            print(f"  Fold {fold+1} TTA AUC = {fold_auc:.4f}")

            if run is not None:
                run.summary["best_val_auc"] = best_auc
                run.summary["best_epoch"]   = best_epoch
                run.summary["tta_auc"]      = fold_auc
                run.log({"tta/auc": fold_auc})

        finally:
            if run is not None:
                run.finish()

    return fold_results, np.array(oof_labels), np.array(oof_probs)


# %%
# Metrics with Bootstrap CIs


# %% [markdown]
# 
# **WHY BOOTSTRAP CIs?**
# 
# With ~200 images across 5 folds, a single point estimate has huge variance.
# Bootstrap CIs quantify uncertainty honestly. Almost no published PD-spiral
# paper reports them — this is an explicit differentiator for this project.
# 
# Method: percentile bootstrap (Efron 1979)
# 1. Resample (y_true, y_pred) n=2000 times with replacement
# 2. Compute metric on each resample
# 3. CI = (2.5th percentile, 97.5th percentile)

# %%
def threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float= 0.5):
    """Compute all metrics at a given decision threshold"""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sensitivity = tp / (tp + fn + 1e-8)
    specificity = tn / (tn + fp + 1e-8)
    return {
        "accuracy"   : accuracy_score(y_true, y_pred),
        "auc"        : roc_auc_score(y_true, y_prob),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1"         : f1_score(y_true, y_pred),
        "mcc"        : matthews_corrcoef(y_true, y_pred),
        "brier"      : float(np.mean((y_prob - y_true) ** 2)),
    }

# %%
def bootstrap_ci(y_true, y_prob, metric_fn, n_resample: int = 2000, ci: float = 0.95):
    """Return (point_estimate, lower_bound, upper_bound) with bootstrap CI."""
    point = metric_fn(y_true, y_prob)
    boot_vals = []
    rng = np.random.default_rng(SEED)
    n   = len(y_true)
    for _ in range(n_resample):
        idx = rng.integers(0, n, size=n)
        try:
            boot_vals.append(metric_fn(y_true[idx], y_prob[idx]))
        except Exception:
            pass
    lo = np.percentile(boot_vals, (1 - ci) / 2 * 100)
    hi = np.percentile(boot_vals, (1 + ci) / 2 * 100)
    return point, lo, hi

# %%
def compute_all_metrics_with_ci(y_true, y_prob):
    """Compute every metric + 95% CI and print a formatted table."""
    all_metrics = threshold_metrics(y_true, y_prob)

    def _sensitivity(yt, yp):
        cm = confusion_matrix(yt, (yp >= 0.5).astype(int), labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        return tp / (tp + fn + 1e-8)

    def _specificity(yt, yp):
        cm = confusion_matrix(yt, (yp >= 0.5).astype(int), labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        return tn / (tn + fp + 1e-8)

    metric_fns = {
        "accuracy"   : lambda yt, yp: accuracy_score(yt, (yp >= 0.5)),
        "auc"        : roc_auc_score,
        "sensitivity": _sensitivity,
        "specificity": _specificity,
        "f1"         : lambda yt, yp: f1_score(yt, (yp >= 0.5)),
        "mcc"        : lambda yt, yp: matthews_corrcoef(yt, (yp >= 0.5)),
        "brier"      : lambda yt, yp: float(np.mean((yp - yt) ** 2)),
    }

    print(f"\n{'Metric':<14} {'Point':>8} {'95% CI lower':>14} {'95% CI upper':>14}")
    print("─" * 55)
    results = {}
    for name, fn in metric_fns.items():
        pt, lo, hi = bootstrap_ci(y_true, y_prob, fn)
        print(f"  {name:<12} {pt:>8.4f} {lo:>14.4f} {hi:>14.4f}")
        results[name] = (pt, lo, hi)
    return results

# %% [markdown]
# **SOFT-VOTE ENSEMBLE:**
#   - Average the three models' P(PD) probabilities.
#   - Equal weights are used by default; weighted averaging by individual fold AUC
#   - can squeeze 0.5-1 pp AUC but adds selection bias — avoided here for honesty.
# 
# `ensemble_prob = (prob_eff + prob_convnext + prob_dino) / 3`
# 
# **WHY ENSEMBLE THESE THREE SPECIFICALLY?**
# Each model makes errors for different reasons:
# 
#     - EfficientNetV2-S: strong local texture/edge features, weaker global shape
#     - ConvNeXt-Tiny: balanced local+global, best-calibrated probabilities
#     - DINOv2 ViT-S/14: global attention, weaker at fine-grained local tremor
# 
#  Errors are partially decorrelated → averaging reduces variance.

# %%
# Soft-voting Ensemble
def soft_vote_ensemble(*prob_arrays):
    stacked = np.stack(prob_arrays, axis=0)
    return stacked.mean(axis=0)

# %% [markdown]
# **HiResCAM vs Grad-CAM — why HiResCAM?**
# 
# Grad-CAM computes `∑_k α_k · A_k where α_k = (1/Z) ∑_ij ∂y^c/∂A_k_ij`
# 
# This "global average pools the gradients" before weighting the feature maps,which throws away spatial gradient information.
# 
# HiResCAM (Draelos & Carin 2021) retains the full spatial gradient:
# 
# `HiResCAM = ∑_k (∂y^c/∂A_k) ⊙ A_k  (element-wise, not globally averaged)`
# 
# Proof:
# for fully-connected heads on top of global avg pool, HiResCAM is provably mathematically equivalent to the true class-discriminative aliency — Grad-CAM is not. On line drawings where a small region of micro-tremor is the diagnostic signal, this fidelity matters.

# %%
def hirescam_overlay(model, img_tensor, img_pil, target_layers, class_idx: int = 1):
    """
    Generate a HiResCAM overlay for a single image.

    Parameters
    ----------
    model         : trained CNN model (EfficientNetV2-S or ConvNeXt-Tiny)
    img_tensor    : (1, 3, H, W) float tensor, normalised
    img_pil       : original PIL image for blending
    target_layers : list of nn.Module — the target conv layer
    class_idx     : 1 = PD class (we explain "why PD predicted")

    Returns
    -------
    cam_image     : np.array (H, W, 3)  RGB image with heatmap overlay
    grayscale_cam : np.array (H, W)     raw saliency map
    """

    cam = HiResCAM(model=model, target_layers=target_layers)
    targets = [ClassifierOutputTarget(class_idx)]
    grayscale_cam = cam(input_tensor=img_tensor, targets=targets)[0]   # (H, W)

    rgb_img = np.float32(img_pil.resize((224, 224))) / 255.0
    cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
    return cam_image, grayscale_cam


# %%
# Compute Attention Rollout for DINOv2 ViT-S/14

def attention_rollout(model: DINOv2head, img_tensor: torch.Tensor):
    """
    Attention Rollout (Abnar & Zuidema 2020) over timm's Attention blocks.

    Capture strategy:
      - timm's Attention uses `F.scaled_dot_product_attention` when
        `fused_attn=True`, which fuses softmax into a single kernel and
        exposes no per-token weights. We temporarily disable that flag
        per block so the non-fused branch runs:
            attn = (q @ k.T * scale).softmax(-1)
            attn = self.attn_drop(attn)
            x    = attn @ v
      - A forward hook on `blk.attn.attn_drop` then yields the post-softmax
        attention matrix of shape (B, heads, N, N). In eval mode dropout
        is identity, so this equals the true softmax output.

    Returns a (224, 224) heatmap of CLS→patch attention in [0, 1].
    """
    model.eval()
    attn_maps = []

    hooks = []
    saved_fused = []
    for blk in model.backbone.blocks:
        saved_fused.append(getattr(blk.attn, "fused_attn", False))
        blk.attn.fused_attn = False

        def _hook(m, inp, out, storage=attn_maps):
            # inp[0] is the pre-dropout softmax output: (B, heads, N, N)
            storage.append(inp[0].detach())
        hooks.append(blk.attn.attn_drop.register_forward_hook(_hook))

    try:
        with torch.no_grad():
            _ = model.backbone.forward_features(img_tensor)
    finally:
        for h in hooks:
            h.remove()
        for blk, val in zip(model.backbone.blocks, saved_fused):
            blk.attn.fused_attn = val

    if not attn_maps:
        print("Warning: no attention weights captured — check timm ViT version")
        return np.zeros((224, 224))

    # All maps share shape (B, heads, N, N); derive grid from N-1 (CLS excluded).
    n_tokens = attn_maps[0].shape[-1]
    n_patches = n_tokens - 1
    grid = int(round(n_patches ** 0.5))
    assert grid * grid == n_patches, f"non-square patch grid: {n_patches}"

    # Rollout: iterative product of (head-averaged + residual-skipped + renormed)
    rollout = torch.eye(n_tokens, device=img_tensor.device)
    for attn in attn_maps:
        attn = attn.mean(dim=1)[0]   # avg over heads, take batch element 0: (N, N)
        attn = 0.5 * attn + 0.5 * torch.eye(n_tokens, device=attn.device)
        attn = attn / attn.sum(dim=-1, keepdim=True)
        rollout = attn @ rollout

    # CLS row → per-patch saliency, reshape to grid and bilinear upsample to 224.
    cls_attn = rollout[0, 1:].reshape(grid, grid).cpu().numpy()
    cls_attn = (cls_attn - cls_attn.min()) / (cls_attn.max() - cls_attn.min() + 1e-8)
    from PIL import Image as PImage
    cls_attn_upsampled = np.array(
        PImage.fromarray((cls_attn * 255).astype(np.uint8))
              .resize((224, 224), PImage.BILINEAR)
    ) / 255.0

    return cls_attn_upsampled

# %%
# Reliability Diagram for Calibration

def plot_reliability_diagram(y_true, y_prob, model_name: str, ax):
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10)
    ax.plot(mean_pred, frac_pos, "s-", label=model_name)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives (actual PD rate)")
    ax.set_title(f"Calibration — {model_name}")
    ax.legend()
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)

# %%
def _run_xai_visualisation(sample_paths, wandb_table=None, oof_lookup=None):
    """Generate HiResCAM and Attention Rollout overlays for a set of images.

    If `wandb_table` is provided, append one row per sample with the four
    panels embedded as wandb.Image cells. `oof_lookup` is an optional
    {path: (true_label, p_ensemble)} mapping used to populate label/score
    columns in the table.
    """
    os.makedirs("./outputs/xai", exist_ok=True)
    val_tfm = build_transforms("val")

    # Load best fold-1 checkpoints
    eff_model = build_efficientnetv2s(CFG["num_classes"]).to(DEVICE)
    eff_model.load_state_dict(torch.load("./checkpoints/efficientnetv2s_fold1.pth"))
    eff_model.eval()

    cnx_model = build_convnext_tiny(CFG["num_classes"]).to(DEVICE)
    cnx_model.load_state_dict(torch.load("./checkpoints/convnext_tiny_fold1.pth"))
    cnx_model.eval()

    dino_model = DINOv2head(num_classes=CFG["num_classes"]).to(DEVICE)
    dino_model.load_state_dict(torch.load("./checkpoints/dinov2_fold1.pth"))
    dino_model.eval()

    for path in sample_paths:
        img_pil = Image.open(path).convert("RGB")
        img_tensor = val_tfm(img_pil).unsqueeze(0).to(DEVICE)
        stem = Path(path).stem

        original_arr = np.array(img_pil.resize((224, 224)))

        # HiResCAM — EfficientNetV2-S
        cam_eff, _ = hirescam_overlay(
            eff_model, img_tensor, img_pil,
            get_efficientnetv2s_cam_layer(eff_model),
        )
        # HiResCAM — ConvNeXt-Tiny
        cam_cnx, _ = hirescam_overlay(
            cnx_model, img_tensor, img_pil,
            get_convnext_cam_layer(cnx_model),
        )
        # Attention Rollout — DINOv2
        rollout = attention_rollout(dino_model, img_tensor)
        rgb_img = np.float32(img_pil.resize((224, 224))) / 255.0
        attn_overlay = show_cam_on_image(rgb_img, rollout, use_rgb=True)

        # 4-panel matplotlib figure (existing on-disk behaviour preserved)
        fig, axes = plt.subplots(1, 4, figsize=(18, 4))
        axes[0].imshow(original_arr); axes[0].set_title("Original"); axes[0].axis("off")
        axes[1].imshow(cam_eff); axes[1].set_title("HiResCAM\nEfficientNetV2-S"); axes[1].axis("off")
        axes[2].imshow(cam_cnx); axes[2].set_title("HiResCAM\nConvNeXt-Tiny"); axes[2].axis("off")
        axes[3].imshow(attn_overlay); axes[3].set_title("Attention Rollout\nDINOv2 ViT-S/14"); axes[3].axis("off")

        plt.suptitle(f"XAI — {stem}", fontsize=12)
        plt.tight_layout()
        out_path = f"./outputs/xai/{stem}_xai.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved XAI overlay: {out_path}")

        if wandb_table is not None:
            true_label, p_pred = (None, None)
            if oof_lookup is not None and path in oof_lookup:
                true_label, p_pred = oof_lookup[path]
            wandb_table.add_data(
                path,
                "PD" if true_label == 1 else ("HC" if true_label == 0 else "?"),
                float(p_pred) if p_pred is not None else float("nan"),
                wandb.Image(original_arr, caption="Original"),
                wandb.Image(cam_eff,      caption="HiResCAM EfficientNetV2-S"),
                wandb.Image(cam_cnx,      caption="HiResCAM ConvNeXt-Tiny"),
                wandb.Image(attn_overlay, caption="Attention Rollout DINOv2"),
            )


# %%
# Full Experiment Runner

def run_experiment_01():
    """
    End-to-end orchestrator with W&B tracking:
      1. Load dataset, compute subject-stratified splits
      2. Train all three models across 5 folds (one wandb run per fold)
      3. Ensemble OOF predictions
      4. Compute metrics + CIs
      5. Open one final eval wandb run that logs:
           - oof_metrics table (4 models × 7 metrics with bootstrap CIs)
           - fold_summary table (per-fold TTA AUC)
           - oof_predictions table (per-image probabilities)
           - confusion_matrix / roc / pr plots per model + ensemble
           - reliability_diagrams as wandb.Image
           - xai_overlays table (3 sample images × 4 panels)
           - best-fold model checkpoint per model as wandb.Artifact
    """
    print("=" * 65)
    print("EXPERIMENT 01 — Honest-Benchmark PD-Spiral with XAI")
    print("=" * 65)

    # ── Dataset ──────────────────────────────────────────────────────────
    full_dataset = HandPDDataset(CFG["data_root"], transform=None)
    print(f"Dataset loaded: {len(full_dataset)} images")
    splits = get_subject_stratified_splits(full_dataset, CFG["n_folds"])

    # ── Train each model ─────────────────────────────────────────────────
    oof_by_model     = {}
    fold_results_all = {}
    oof_metrics_all  = {}

    for model_name in ["efficientnetv2s", "convnext_tiny", "dinov2"]:
        print(f"\n{'─'*65}\nTraining {model_name.upper()}\n{'─'*65}")
        fold_results, oof_labels, oof_probs = train_model(
            model_name, full_dataset, splits, CFG, DEVICE
        )
        oof_by_model[model_name]     = (oof_labels, oof_probs)
        fold_results_all[model_name] = fold_results

        print(f"\n{model_name.upper()} — OOF Metrics (subject-stratified):")
        oof_metrics_all[model_name] = compute_all_metrics_with_ci(oof_labels, oof_probs)

    # ── Ensemble ─────────────────────────────────────────────────────────
    labels_ens = oof_by_model["efficientnetv2s"][0]   # same labels across models
    ensemble_probs = soft_vote_ensemble(
        oof_by_model["efficientnetv2s"][1],
        oof_by_model["convnext_tiny"][1],
        oof_by_model["dinov2"][1],
    )
    print(f"\n{'='*65}\nENSEMBLE (soft-vote) — OOF Metrics:")
    oof_metrics_all["ensemble"] = compute_all_metrics_with_ci(labels_ens, ensemble_probs)

    # ── Reliability diagram (existing on-disk artifact) ──────────────────
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    model_names = ["efficientnetv2s", "convnext_tiny", "dinov2", "ensemble"]
    prob_arrays = [
        oof_by_model["efficientnetv2s"][1],
        oof_by_model["convnext_tiny"][1],
        oof_by_model["dinov2"][1],
        ensemble_probs,
    ]
    for ax, name, probs in zip(axes, model_names, prob_arrays):
        plot_reliability_diagram(labels_ens, probs, name, ax)
    plt.suptitle(
        "Reliability Diagrams — subject-stratified 5-fold CV\n"
        "(closer to diagonal = better calibrated)",
        y=1.02, fontsize=13
    )
    plt.tight_layout()
    plt.savefig("./outputs/reliability_diagrams.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\nSaved: ./outputs/reliability_diagrams.png")

    # ── XAI sample selection (used by both wandb path and disabled path) ─
    sample_paths = [full_dataset.samples[i][0]
                    for i in random.sample(range(len(full_dataset)), 3)]

    # Reconstruct OOF order: paths in the same order as oof_labels / oof_probs
    oof_paths    = []
    oof_subjects = []
    for _train_idx, val_idx in splits:
        for i in val_idx:
            oof_paths.append(full_dataset.samples[i][0])
            oof_subjects.append(full_dataset.samples[i][2])

    # ── W&B ensemble_eval run ─────────────────────────────────────────────
    eval_run = wandb_init_eval_run(CFG)
    if eval_run is not None:
        try:
            # 1. OOF metrics table — 4 models × 7 metrics = 28 rows
            metrics_table = wandb.Table(columns=["model", "metric", "point", "ci_lo", "ci_hi"])
            for name in model_names:
                for metric, (pt, lo, hi) in oof_metrics_all[name].items():
                    metrics_table.add_data(name, metric, float(pt), float(lo), float(hi))
            eval_run.log({"oof_metrics": metrics_table})

            # 2. Per-fold TTA AUC summary
            fold_table = wandb.Table(columns=["model", "fold", "tta_auc", "best_path"])
            for name in ["efficientnetv2s", "convnext_tiny", "dinov2"]:
                for r in fold_results_all[name]:
                    fold_table.add_data(name, r["fold"], float(r["auc"]), r["best_path"])
            eval_run.log({"fold_summary": fold_table})

            # 3. OOF predictions table (per-image)
            oof_pred_table = wandb.Table(columns=[
                "path", "subject", "label",
                "p_efficientnetv2s", "p_convnext_tiny", "p_dinov2", "p_ensemble",
            ])
            for path, subj, lab, p_eff, p_cnx, p_dino, p_ens in zip(
                oof_paths, oof_subjects, labels_ens,
                oof_by_model["efficientnetv2s"][1],
                oof_by_model["convnext_tiny"][1],
                oof_by_model["dinov2"][1],
                ensemble_probs,
            ):
                oof_pred_table.add_data(
                    path, subj, int(lab),
                    float(p_eff), float(p_cnx), float(p_dino), float(p_ens),
                )
            eval_run.log({"oof_predictions": oof_pred_table})

            # 4. Built-in classification charts per model + ensemble
            for name, probs in zip(model_names, prob_arrays):
                yp = np.asarray(probs)
                y_pred = (yp >= 0.5).astype(int)
                proba_2col = np.stack([1 - yp, yp], axis=1)
                eval_run.log({
                    f"plots/{name}/confusion_matrix": wandb.plot.confusion_matrix(
                        y_true=labels_ens.tolist(), preds=y_pred.tolist(),
                        class_names=["HC", "PD"]),
                    f"plots/{name}/roc": wandb.plot.roc_curve(
                        labels_ens, proba_2col, labels=["HC", "PD"]),
                    f"plots/{name}/pr": wandb.plot.pr_curve(
                        labels_ens, proba_2col, labels=["HC", "PD"]),
                })

            # 5. Reliability diagrams as image
            eval_run.log({"calibration/reliability_diagrams":
                          wandb.Image("./outputs/reliability_diagrams.png")})

            # 6. XAI table — populate via _run_xai_visualisation
            oof_lookup = {
                p: (int(lab), float(p_ens))
                for p, lab, p_ens in zip(oof_paths, labels_ens, ensemble_probs)
            }
            xai_table = wandb.Table(columns=[
                "path", "true_label", "p_ensemble",
                "original", "hirescam_efficientnetv2s",
                "hirescam_convnext_tiny", "attention_rollout_dinov2",
            ])
            _run_xai_visualisation(sample_paths, wandb_table=xai_table, oof_lookup=oof_lookup)
            eval_run.log({"xai_overlays": xai_table})

            # 7. Best-fold model artifacts (one per model)
            for model_name in ["efficientnetv2s", "convnext_tiny", "dinov2"]:
                best = max(fold_results_all[model_name], key=lambda r: r["auc"])
                art = wandb.Artifact(
                    f"{model_name}-best", type="model",
                    metadata={"fold": best["fold"], "tta_auc": float(best["auc"])},
                )
                art.add_file(best["best_path"])
                eval_run.log_artifact(art)

        finally:
            eval_run.finish()
    else:
        # W&B disabled — still produce XAI PNGs locally
        _run_xai_visualisation(sample_paths)

    print("\n✓ Experiment 01 complete.")


# %%
if __name__ == "__main__":
    os.makedirs("./outputs", exist_ok=True)
    os.makedirs("./checkpoints", exist_ok=True)
    run_experiment_01()

# %%



