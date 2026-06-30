# MLCD Stage 5 — Complete Kaggle Test Evaluation (Copy-Paste Notebook)

Use this file in a **brand-new Kaggle notebook**.

## Before you start

1. Create a new Kaggle notebook.
2. Set **Settings → Accelerator → GPU** (T4 or P100).
3. Turn **Internet ON** (needed once for Swin/ImageNet weights).
4. Attach these datasets:
   - Macao Land Change Detection (MLCD) Dataset
   - mlcd_baseline_essential_files
   - mlcd_resnet50_outputs
   - mlcd_stage4_proposed_outputs
5. Delete Kaggle's default first code cell if you want a clean notebook.
6. Paste each cell below **in order**. Run each cell before the next.

## Expected runtime

- Setup cells: ~5–10 minutes (label stats scan is the slow part)
- Stage 5 evaluation: ~15–25 minutes on GPU

## What you get at the end

- Validation threshold sweep
- Validation + **Test (2000 images)** IoU, F1, Precision, Recall, Accuracy
- Prediction visualizations
- Saved CSVs + `mlcd_stage5_evaluation_outputs.zip`

---


---

## NOTEBOOK CELL 1 — MARKDOWN
### Overview

# MLCD Stage 5: Proposed Model Test Evaluation

**Model:** LocalGlobal ResNet34 + SwinV2-T Attention Fusion FPN  
**Goal:** Evaluate the saved best checkpoint on validation + 2000 test images  
**No retraining required**

---

## NOTEBOOK CELL 2 — MARKDOWN
### Cell 1 — Install Dependencies

## Cell 1: Install Dependencies

---

## NOTEBOOK CELL 3 — CODE
### Cell 1 — Install Dependencies

```python
import importlib.util
import subprocess
import sys

def ensure_package(package_name, import_name=None):
    import_name = import_name or package_name
    if importlib.util.find_spec(import_name) is None:
        print(f"Installing: {package_name}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package_name])
    else:
        print(f"Available: {import_name}")

packages = {
    "timm": "timm",
    "opencv-python-headless": "cv2",
}

for package, import_name in packages.items():
    ensure_package(package, import_name)

print("Dependency check complete.")
```

---

## NOTEBOOK CELL 4 — MARKDOWN
### Cell 2 — Imports

## Cell 2: Imports

---

## NOTEBOOK CELL 5 — CODE
### Cell 2 — Imports

```python
from pathlib import Path
from collections import defaultdict
import zipfile
import shutil
import random
import time
import gc

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from tqdm.auto import tqdm
from IPython.display import display, FileLink

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import timm
from torchvision.models import resnet34, ResNet34_Weights

print("timm version:", timm.__version__)
```

---

## NOTEBOOK CELL 6 — MARKDOWN
### Cell 3 — Configuration

## Cell 3: Configuration

---

## NOTEBOOK CELL 7 — CODE
### Cell 3 — Configuration

```python
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUT_DIR = Path("/kaggle/working/mlcd_stage4_local_global")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATASET_SLUG = "macao-land-change-detection-mlcd-dataset"
SPLITS = ["train", "test"]
SUBDIRS = ["A", "B", "label"]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

IMAGE_SIZE = 256
BATCH_SIZE = 8
NUM_WORKERS = 0

VAL_RATIO = 0.15
LABEL_POLICY = "nonzero_is_change"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

print("Device:", DEVICE)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("Output dir:", OUTPUT_DIR)
```

---

## NOTEBOOK CELL 8 — MARKDOWN
### Cell 4 — Restore Saved Artifacts

## Cell 4: Restore Baseline Artifacts

---

## NOTEBOOK CELL 9 — CODE
### Cell 4 — Restore Saved Artifacts

```python
ARTIFACT_DIR = OUTPUT_DIR / "baseline_artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

zip_files = list(Path("/kaggle/input").rglob("*.zip"))

print("Zip files found:")
for z in zip_files:
    print(z)

for zip_path in zip_files:
    print("\nExtracting:", zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(ARTIFACT_DIR)

# Also copy already-extracted common files from Kaggle datasets, if present.
wanted_patterns = [
    "*.csv",
    "*.json",
    "*.pth",
]

for pattern in wanted_patterns:
    for src in Path("/kaggle/input").rglob(pattern):
        dst = ARTIFACT_DIR / src.name
        if not dst.exists():
            try:
                shutil.copy2(src, dst)
            except Exception as e:
                print("Could not copy:", src, "|", e)

print("\nArtifact files available:")
for p in sorted(ARTIFACT_DIR.glob("*")):
    print(p.name, "|", round(p.stat().st_size / 1024**2, 2), "MB")
```

---

## NOTEBOOK CELL 10 — MARKDOWN
### Cell 5 — Find MLCD Dataset Root

## Cell 6: Find MLCD Dataset Root

---

## NOTEBOOK CELL 11 — CODE
### Cell 5 — Find MLCD Dataset Root

```python
def looks_like_mlcd_root(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    
    for split in SPLITS:
        if all((path / split / subdir).is_dir() for subdir in SUBDIRS):
            return True
    
    return False


def find_mlcd_root() -> Path:
    candidates = [
        Path("/kaggle/input") / DATASET_SLUG / "MacaoCD" / "MacaoCD",
        Path("/kaggle/input") / DATASET_SLUG / "MacaoCD",
        Path("/kaggle/input") / DATASET_SLUG,
        Path("/kaggle/input"),
    ]
    
    for candidate in candidates:
        if looks_like_mlcd_root(candidate):
            return candidate
    
    for train_dir in Path("/kaggle/input").rglob("train"):
        candidate = train_dir.parent
        if looks_like_mlcd_root(candidate):
            return candidate
    
    raise FileNotFoundError("Could not find MLCD dataset root. Attach the MLCD dataset.")


DATA_ROOT = find_mlcd_root()
print("MLCD root:", DATA_ROOT)
```

---

## NOTEBOOK CELL 12 — MARKDOWN
### Cell 6 — Rebuild Valid Sample Table

## Cell 7: Rebuild Valid Sample Table

---

## NOTEBOOK CELL 13 — CODE
### Cell 6 — Rebuild Valid Sample Table

```python
def index_image_files(folder: Path):
    files = sorted([p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS])
    index = {}
    duplicates = defaultdict(list)
    
    for path in files:
        key = path.stem
        if key in index:
            duplicates[key].append(path)
        else:
            index[key] = path
    
    return index, duplicates


def collect_split_pairs(split: str):
    indexes = {}
    
    for subdir in SUBDIRS:
        indexes[subdir], _ = index_image_files(DATA_ROOT / split / subdir)
    
    paired_keys = set(indexes["A"]) & set(indexes["B"]) & set(indexes["label"])
    all_keys = set(indexes["A"]) | set(indexes["B"]) | set(indexes["label"])
    skipped_keys = sorted(all_keys - paired_keys)
    
    rows = []
    for key in sorted(paired_keys):
        rows.append({
            "split": split,
            "sample_id": key,
            "A_path": indexes["A"][key],
            "B_path": indexes["B"][key],
            "label_path": indexes["label"][key],
        })
    
    missing_rows = []
    for key in skipped_keys:
        missing_rows.append({
            "split": split,
            "sample_id": key,
            "has_A": key in indexes["A"],
            "has_B": key in indexes["B"],
            "has_label": key in indexes["label"],
        })
    
    return pd.DataFrame(rows), pd.DataFrame(missing_rows)


pair_frames = []
missing_frames = []

for split in SPLITS:
    pairs_df, missing_df = collect_split_pairs(split)
    pair_frames.append(pairs_df)
    missing_frames.append(missing_df)

samples_df = pd.concat(pair_frames, ignore_index=True)
missing_df = pd.concat(missing_frames, ignore_index=True)

print("Valid paired samples:", len(samples_df))
display(samples_df.groupby("split").size().rename("valid_pairs").reset_index())

print("Skipped incomplete samples:", len(missing_df))
display(missing_df)
```

---

## NOTEBOOK CELL 14 — MARKDOWN
### Cell 7 — Recompute Label Stats

## Cell 8: Recompute Label Stats

---

## NOTEBOOK CELL 15 — CODE
### Cell 7 — Recompute Label Stats

```python
def read_rgb(path: Path):
    return np.array(Image.open(path).convert("RGB"))


def read_label(path: Path):
    label = np.array(Image.open(path))
    if label.ndim == 3:
        label = label.max(axis=-1)
    return label


label_rows = []

for row in tqdm(samples_df.itertuples(index=False), total=len(samples_df), desc="Recomputing label stats"):
    label = read_label(row.label_path)
    mask = label > 0
    
    total_pixels = int(mask.size)
    changed_pixels = int(mask.sum())
    unchanged_pixels = total_pixels - changed_pixels
    
    label_rows.append({
        "split": row.split,
        "sample_id": row.sample_id,
        "changed_pixels": changed_pixels,
        "unchanged_pixels": unchanged_pixels,
        "change_ratio": changed_pixels / total_pixels,
    })

label_stats_df = pd.DataFrame(label_rows)
samples_df = samples_df.merge(label_stats_df, on=["split", "sample_id"], how="left")

display(
    samples_df.groupby("split")["change_ratio"]
    .describe(percentiles=[0.25, 0.5, 0.75])
    .round(4)
)
```

---

## NOTEBOOK CELL 16 — MARKDOWN
### Cell 8 — Build Train / Val / Test DataLoaders

## Cell 9: Build Train/Val/Test DataLoaders

---

## NOTEBOOK CELL 17 — CODE
### Cell 8 — Build Train / Val / Test DataLoaders

```python
train_full_df = samples_df[samples_df["split"] == "train"].copy().reset_index(drop=True)
test_df = samples_df[samples_df["split"] == "test"].copy().reset_index(drop=True)

train_full_df["change_bin"] = pd.cut(
    train_full_df["change_ratio"],
    bins=[-0.001, 0.0, 0.1, 0.3, 0.6, 1.0],
    labels=["zero", "tiny", "small", "medium", "large"]
)

val_indices = []

for bin_name, group in train_full_df.groupby("change_bin", observed=True):
    sampled = group.sample(frac=VAL_RATIO, random_state=SEED)
    val_indices.extend(sampled.index.tolist())

val_df = train_full_df.loc[val_indices].copy().reset_index(drop=True)
train_df = train_full_df.drop(index=val_indices).copy().reset_index(drop=True)

train_df = train_df.drop(columns=["change_bin"])
val_df = val_df.drop(columns=["change_bin"])

print("Train:", len(train_df))
print("Val:", len(val_df))
print("Test:", len(test_df))
print("Train/Val overlap:", len(set(train_df["sample_id"]) & set(val_df["sample_id"])))


def normalize_image(image):
    image = image.astype(np.float32) / 255.0
    image = (image - IMAGENET_MEAN) / IMAGENET_STD
    return image


def apply_joint_augmentation(A, B, mask):
    if random.random() < 0.5:
        A = np.fliplr(A)
        B = np.fliplr(B)
        mask = np.fliplr(mask)

    if random.random() < 0.5:
        A = np.flipud(A)
        B = np.flipud(B)
        mask = np.flipud(mask)

    k = random.randint(0, 3)
    if k > 0:
        A = np.rot90(A, k)
        B = np.rot90(B, k)
        mask = np.rot90(mask, k)

    return A.copy(), B.copy(), mask.copy()


class MLCDChangeDataset(Dataset):
    def __init__(self, dataframe, augment=False):
        self.df = dataframe.reset_index(drop=True)
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        A = read_rgb(row.A_path)
        B = read_rgb(row.B_path)
        label = read_label(row.label_path)

        mask = (label > 0).astype(np.float32)

        if self.augment:
            A, B, mask = apply_joint_augmentation(A, B, mask)

        A = normalize_image(A)
        B = normalize_image(B)

        A = torch.from_numpy(A).permute(2, 0, 1).float()
        B = torch.from_numpy(B).permute(2, 0, 1).float()
        mask = torch.from_numpy(mask).unsqueeze(0).float()

        return {
            "A": A,
            "B": B,
            "mask": mask,
            "sample_id": row.sample_id,
        }


train_dataset = MLCDChangeDataset(train_df, augment=True)
val_dataset = MLCDChangeDataset(val_df, augment=False)
test_dataset = MLCDChangeDataset(test_df, augment=False)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

batch = next(iter(train_loader))

print("A:", batch["A"].shape)
print("B:", batch["B"].shape)
print("mask:", batch["mask"].shape)
print("mask unique:", torch.unique(batch["mask"]))
```

---

## NOTEBOOK CELL 18 — MARKDOWN
### Cell 9 — Choose SwinV2 Backbone

## Cell 11: Choose SwinV2 Backbone Safely

---

## NOTEBOOK CELL 19 — CODE
### Cell 9 — Choose SwinV2 Backbone

```python
preferred_models = [
    "swinv2_tiny_window8_256",
    "swinv2_tiny_window16_256",
    "swinv2_small_window8_256",
    "swinv2_small_window16_256",
]

available_models = set(timm.list_models("*swin*"))

SWIN_MODEL_NAME = None

for name in preferred_models:
    if name in available_models:
        SWIN_MODEL_NAME = name
        break

if SWIN_MODEL_NAME is None:
    print("Preferred 256-size Swin/SwinV2 model not found. Showing available candidates:")
    for name in sorted(available_models):
        print(name)
    raise ValueError("No 256-compatible Swin/SwinV2 model found.")

print("Selected Swin model:", SWIN_MODEL_NAME)
```

---

## NOTEBOOK CELL 20 — MARKDOWN
### Cell 10 — Proposed Model Architecture

## Cell 13: Proposed CNN + SwinV2 Local-Global Model

---

## NOTEBOOK CELL 21 — CODE
### Cell 10 — Proposed Model Architecture

```python
class ResNet34LocalEncoder(nn.Module):
    def __init__(self, use_pretrained=True):
        super().__init__()
        
        if use_pretrained:
            weights = ResNet34_Weights.IMAGENET1K_V1
            backbone = resnet34(weights=weights)
            print("Loaded ImageNet-pretrained ResNet34 local branch.")
        else:
            backbone = resnet34(weights=None)
            print("Loaded ResNet34 local branch without pretrained weights.")
        
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def forward(self, x):
        c0 = self.relu(self.bn1(self.conv1(x)))   # [B, 64, 128, 128]
        x = self.maxpool(c0)                      # [B, 64, 64, 64]
        c1 = self.layer1(x)                       # [B, 64, 64, 64]
        c2 = self.layer2(c1)                      # [B, 128, 32, 32]
        c3 = self.layer3(c2)                      # [B, 256, 16, 16]
        c4 = self.layer4(c3)                      # [B, 512, 8, 8]
        return [c1, c2, c3, c4]


class SwinV2GlobalEncoder(nn.Module):
    def __init__(self, model_name, pretrained=True):
        super().__init__()
        
        self.model_name = model_name
        self.encoder = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3)
        )
        
        self.channels = [item["num_chs"] for item in self.encoder.feature_info]
        print("Loaded Swin global branch:", model_name)
        print("Swin channels:", self.channels)

    def forward(self, x):
        features = self.encoder(x)
        
        # timm SwinV2 returns NHWC, convert to NCHW.
        nchw_features = []
        for feat in features:
            if feat.shape[1] not in self.channels and feat.shape[-1] in self.channels:
                feat = feat.permute(0, 3, 1, 2).contiguous()
            nchw_features.append(feat)
        
        return nchw_features


class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class AttentionFusionBlock(nn.Module):
    def __init__(self, local_channels, global_channels, out_channels):
        super().__init__()
        
        self.local_proj = nn.Conv2d(local_channels, out_channels, kernel_size=1, bias=False)
        self.global_proj = nn.Conv2d(global_channels, out_channels, kernel_size=1, bias=False)
        
        self.attention = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, 2, kernel_size=1)
        )
        
        self.refine = ConvBNReLU(out_channels, out_channels)

    def forward(self, local_feat, global_feat):
        local_feat = self.local_proj(local_feat)
        global_feat = self.global_proj(global_feat)
        
        if global_feat.shape[-2:] != local_feat.shape[-2:]:
            global_feat = F.interpolate(
                global_feat,
                size=local_feat.shape[-2:],
                mode="bilinear",
                align_corners=False
            )
        
        weights = self.attention(torch.cat([local_feat, global_feat], dim=1))
        weights = torch.softmax(weights, dim=1)
        
        local_weight = weights[:, 0:1]
        global_weight = weights[:, 1:2]
        
        fused = local_weight * local_feat + global_weight * global_feat
        fused = self.refine(fused)
        
        return fused, weights


class LocalGlobalSwinChangeDetector(nn.Module):
    def __init__(
        self,
        swin_model_name,
        decoder_channels=128,
        use_pretrained=True
    ):
        super().__init__()
        
        self.local_encoder = ResNet34LocalEncoder(use_pretrained=use_pretrained)
        self.global_encoder = SwinV2GlobalEncoder(
            model_name=swin_model_name,
            pretrained=use_pretrained
        )
        
        local_channels = [64, 128, 256, 512]
        global_channels = self.global_encoder.channels
        
        self.fuse1 = AttentionFusionBlock(local_channels[0], global_channels[0], decoder_channels)
        self.fuse2 = AttentionFusionBlock(local_channels[1], global_channels[1], decoder_channels)
        self.fuse3 = AttentionFusionBlock(local_channels[2], global_channels[2], decoder_channels)
        self.fuse4 = AttentionFusionBlock(local_channels[3], global_channels[3], decoder_channels)
        
        self.smooth3 = ConvBNReLU(decoder_channels, decoder_channels)
        self.smooth2 = ConvBNReLU(decoder_channels, decoder_channels)
        self.smooth1 = ConvBNReLU(decoder_channels, decoder_channels)
        
        self.segmentation_head = nn.Sequential(
            ConvBNReLU(decoder_channels, 64),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBNReLU(64, 32),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBNReLU(32, 16),
            nn.Conv2d(16, 1, kernel_size=1)
        )

    def forward(self, A, B, return_shapes=False, return_attention=False):
        local_A = self.local_encoder(A)
        local_B = self.local_encoder(B)
        
        global_A = self.global_encoder(A)
        global_B = self.global_encoder(B)
        
        local_diffs = [torch.abs(a - b) for a, b in zip(local_A, local_B)]
        global_diffs = [torch.abs(a - b) for a, b in zip(global_A, global_B)]
        
        f1, w1 = self.fuse1(local_diffs[0], global_diffs[0])  # 64x64
        f2, w2 = self.fuse2(local_diffs[1], global_diffs[1])  # 32x32
        f3, w3 = self.fuse3(local_diffs[2], global_diffs[2])  # 16x16
        f4, w4 = self.fuse4(local_diffs[3], global_diffs[3])  # 8x8
        
        p4 = f4
        p3 = f3 + F.interpolate(p4, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        p3 = self.smooth3(p3)
        
        p2 = f2 + F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.smooth2(p2)
        
        p1 = f1 + F.interpolate(p2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        p1 = self.smooth1(p1)
        
        logits = self.segmentation_head(p1)
        
        outputs = logits
        
        if return_shapes or return_attention:
            extra = {}
            
            if return_shapes:
                extra["shapes"] = {
                    "A": A.shape,
                    "B": B.shape,
                    "local_diff_1": local_diffs[0].shape,
                    "local_diff_2": local_diffs[1].shape,
                    "local_diff_3": local_diffs[2].shape,
                    "local_diff_4": local_diffs[3].shape,
                    "global_diff_1": global_diffs[0].shape,
                    "global_diff_2": global_diffs[1].shape,
                    "global_diff_3": global_diffs[2].shape,
                    "global_diff_4": global_diffs[3].shape,
                    "fused_1": f1.shape,
                    "fused_2": f2.shape,
                    "fused_3": f3.shape,
                    "fused_4": f4.shape,
                    "decoder_p3": p3.shape,
                    "decoder_p2": p2.shape,
                    "decoder_p1": p1.shape,
                    "logits": logits.shape,
                }
            
            if return_attention:
                extra["attention"] = [w1, w2, w3, w4]
            
            outputs = (logits, extra)
        
        return outputs
```

---

## NOTEBOOK CELL 22 — MARKDOWN
### Cell 11 — GPU Memory Helper

### GPU Memory Helper

---

## NOTEBOOK CELL 23 — CODE
### Cell 11 — GPU Memory Helper

```python
def get_gpu_memory_string():
    if not torch.cuda.is_available():
        return "GPU: unavailable"

    allocated = torch.cuda.memory_allocated(0) / 1024**3
    reserved = torch.cuda.memory_reserved(0) / 1024**3

    return f"GPU alloc: {allocated:.2f} GB | reserved: {reserved:.2f} GB"

print(get_gpu_memory_string())
```

---

## NOTEBOOK CELL 24 — MARKDOWN
### Cell 12 — Losses and Metrics

## Cell 16: Losses and Metrics

---

## NOTEBOOK CELL 25 — CODE
### Cell 12 — Losses and Metrics

```python
class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs = probs.view(probs.size(0), -1)
        targets = targets.view(targets.size(0), -1)

        intersection = (probs * targets).sum(dim=1)
        union = probs.sum(dim=1) + targets.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    def __init__(self, pos_weight=None, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        dice_loss = self.dice(logits, targets)
        total_loss = self.bce_weight * bce_loss + self.dice_weight * dice_loss

        return total_loss, {
            "bce": bce_loss.detach(),
            "dice": dice_loss.detach(),
        }


class BinaryMetricMeter:
    def __init__(self, threshold=0.5, eps=1e-7):
        self.threshold = threshold
        self.eps = eps
        self.reset()

    def reset(self):
        self.tp = 0.0
        self.fp = 0.0
        self.fn = 0.0
        self.tn = 0.0

    @torch.no_grad()
    def update(self, logits, targets):
        probs = torch.sigmoid(logits)
        preds = (probs >= self.threshold).float()
        targets = targets.float()

        self.tp += (preds * targets).sum().item()
        self.fp += (preds * (1 - targets)).sum().item()
        self.fn += ((1 - preds) * targets).sum().item()
        self.tn += ((1 - preds) * (1 - targets)).sum().item()

    def compute(self):
        precision = self.tp / (self.tp + self.fp + self.eps)
        recall = self.tp / (self.tp + self.fn + self.eps)
        f1 = 2 * precision * recall / (precision + recall + self.eps)
        iou = self.tp / (self.tp + self.fp + self.fn + self.eps)
        accuracy = (self.tp + self.tn) / (self.tp + self.tn + self.fp + self.fn + self.eps)

        return {
            "iou": iou,
            "f1": f1,
            "precision": precision,
            "recall": recall,
            "accuracy": accuracy,
        }


def format_metrics(metrics):
    return " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
```

---

## NOTEBOOK CELL 26 — MARKDOWN
### Cell 13 — Evaluation DataLoaders (Batch Size 8)

## Cell 22: Batch Size 8 Evaluation Loaders

---

## NOTEBOOK CELL 27 — CODE
### Cell 13 — Evaluation DataLoaders (Batch Size 8)

```python
BATCH_SIZE_PROPOSED_FULL = 8

train_loader_proposed_full = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE_PROPOSED_FULL,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True
)

val_loader_proposed_full = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE_PROPOSED_FULL,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True
)

test_loader_proposed_full = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE_PROPOSED_FULL,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True
)

print("Evaluation dataloaders ready.")
print("Train samples:", len(train_dataset), "| batches:", len(train_loader_proposed_full))
print("Val samples:", len(val_dataset), "| batches:", len(val_loader_proposed_full))
print("Test samples:", len(test_dataset), "| batches:", len(test_loader_proposed_full))

if len(test_dataset) != 2000:
    print("Warning: expected 2000 test samples.")

batch = next(iter(test_loader_proposed_full))
print("Sample batch A:", batch["A"].shape)
print("Sample batch B:", batch["B"].shape)
print("Sample batch mask:", batch["mask"].shape)
```

---

## NOTEBOOK CELL 28 — MARKDOWN
### Cell 14 — Stage 5 Intro

## Stage 5: Final Evaluation on Validation + Test (2000 images)

Run this section **after** setup cells 1-18, 22, 26, 29, 34, and 46.

Do **not** rerun full training (cells 50-54). Attach these Kaggle datasets:
- Macao Land Change Detection (MLCD) Dataset
- mlcd_baseline_essential_files
- mlcd_resnet50_outputs
- mlcd_stage4_proposed_outputs

---

## NOTEBOOK CELL 29 — CODE
### Cell 15 — Load Best Checkpoint

```python
EVAL_BATCH_SIZE = 8
USE_AMP = torch.cuda.is_available()

changed_pixels_train = int(train_df["changed_pixels"].sum())
unchanged_pixels_train = int(train_df["unchanged_pixels"].sum())
pos_weight_value = unchanged_pixels_train / max(changed_pixels_train, 1)
pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=DEVICE)

criterion = BCEDiceLoss(
    pos_weight=pos_weight,
    bce_weight=0.5,
    dice_weight=0.5,
)

PROPOSED_FULL_BEST_PATH = OUTPUT_DIR / "local_global_resnet34_swinv2_full_best.pth"
PROPOSED_RESULTS_PATH = OUTPUT_DIR / "proposed_local_global_results.csv"
PROPOSED_SUMMARY_PATH = OUTPUT_DIR / "proposed_local_global_summary.csv"
PROPOSED_VAL_SWEEP_PATH = OUTPUT_DIR / "proposed_local_global_val_threshold_sweep.csv"

checkpoint_candidates = [
    PROPOSED_FULL_BEST_PATH,
    ARTIFACT_DIR / "local_global_resnet34_swinv2_full_best.pth",
    OUTPUT_DIR / "local_global_resnet34_swinv2_full_last.pth",
    ARTIFACT_DIR / "local_global_resnet34_swinv2_full_last.pth",
]

CHECKPOINT_PATH = next((p for p in checkpoint_candidates if p.exists()), None)
if CHECKPOINT_PATH is None:
    raise FileNotFoundError(
        "Could not find proposed checkpoint. Attach mlcd_stage4_proposed_outputs and rerun Cell 8."
    )

print("Checkpoint:", CHECKPOINT_PATH)
print("Checkpoint MB:", round(CHECKPOINT_PATH.stat().st_size / 1024**2, 2))

gc.collect()
torch.cuda.empty_cache()

PROPOSED_DECODER_CHANNELS = 128
eval_model = LocalGlobalSwinChangeDetector(
    swin_model_name=SWIN_MODEL_NAME,
    decoder_channels=PROPOSED_DECODER_CHANNELS,
    use_pretrained=True,
).to(DEVICE)

checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
eval_model.load_state_dict(checkpoint["model_state_dict"])
eval_model.eval()

print("Loaded checkpoint epoch:", checkpoint.get("epoch"))
print("Stored best val IoU:", checkpoint.get("best_val_iou"))
print("Test samples:", len(test_dataset))
print("Validation samples:", len(val_dataset))
print(get_gpu_memory_string())
```

---

## NOTEBOOK CELL 30 — CODE
### Cell 16 — Evaluation Helper Functions

```python
def denormalize_image(tensor):
    image = tensor.detach().cpu().permute(1, 2, 0).numpy()
    image = image * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(image, 0.0, 1.0)


@torch.no_grad()
def evaluate_model_global(model, loader, criterion, threshold=0.5, split_name="Test"):
    model.eval()

    running_loss = 0.0
    running_bce = 0.0
    running_dice = 0.0
    completed = 0

    meter = BinaryMetricMeter(threshold=threshold)

    for batch in tqdm(loader, desc=f"Evaluating {split_name}"):
        A = batch["A"].to(DEVICE, non_blocking=True)
        B = batch["B"].to(DEVICE, non_blocking=True)
        masks = batch["mask"].to(DEVICE, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=USE_AMP):
            logits = model(A, B)
            loss, loss_parts = criterion(logits, masks)

        meter.update(logits, masks)

        running_loss += loss.item()
        running_bce += loss_parts["bce"].item()
        running_dice += loss_parts["dice"].item()
        completed += 1

    metrics = meter.compute()

    results = {
        "loss": running_loss / max(completed, 1),
        "bce": running_bce / max(completed, 1),
        "dice": running_dice / max(completed, 1),
        **metrics,
    }

    print(f"{split_name} results @ threshold {threshold:.4f}:")
    print(format_metrics(results))

    return results


@torch.no_grad()
def streaming_threshold_sweep_eval(model, loader, thresholds=None):
    if thresholds is None:
        thresholds = np.arange(0.05, 0.96, 0.05)

    model.eval()
    meters = {float(th): BinaryMetricMeter(threshold=float(th)) for th in thresholds}

    for batch in tqdm(loader, desc="Validation threshold sweep"):
        A = batch["A"].to(DEVICE, non_blocking=True)
        B = batch["B"].to(DEVICE, non_blocking=True)
        masks = batch["mask"].to(DEVICE, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=USE_AMP):
            logits = model(A, B)

        for meter in meters.values():
            meter.update(logits, masks)

    rows = [{"threshold": th, **meter.compute()} for th, meter in meters.items()]
    sweep_df = pd.DataFrame(rows).sort_values("iou", ascending=False).reset_index(drop=True)
    return sweep_df


@torch.no_grad()
def visualize_predictions(model, loader, threshold=0.5, max_samples=8):
    model.eval()

    batch = next(iter(loader))
    A = batch["A"].to(DEVICE)
    B = batch["B"].to(DEVICE)
    masks = batch["mask"].to(DEVICE)

    with torch.cuda.amp.autocast(enabled=USE_AMP):
        logits = model(A, B)
        probs = torch.sigmoid(logits)

    n = min(max_samples, A.shape[0])
    fig, axes = plt.subplots(n, 5, figsize=(16, 3 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for i in range(n):
        A_img = denormalize_image(A[i])
        B_img = denormalize_image(B[i])
        gt = masks[i, 0].detach().cpu().numpy()
        prob = probs[i, 0].detach().cpu().numpy()
        pred = (prob >= threshold).astype(np.float32)

        axes[i, 0].imshow(A_img)
        axes[i, 0].set_title(f"A | {batch['sample_id'][i]}")
        axes[i, 1].imshow(B_img)
        axes[i, 1].set_title("B")
        axes[i, 2].imshow(gt, cmap="gray", vmin=0, vmax=1)
        axes[i, 2].set_title("Ground Truth")
        axes[i, 3].imshow(prob, cmap="magma", vmin=0, vmax=1)
        axes[i, 3].set_title("Predicted Probability")
        axes[i, 4].imshow(pred, cmap="gray", vmin=0, vmax=1)
        axes[i, 4].set_title(f"Prediction @ {threshold:.2f}")

        for j in range(5):
            axes[i, j].axis("off")

    plt.tight_layout()
    plt.show()
```

---

## NOTEBOOK CELL 31 — CODE
### Cell 17 — Validation Threshold Sweep

```python
proposed_val_sweep_df = streaming_threshold_sweep_eval(
    eval_model,
    val_loader_proposed_full,
)

display(proposed_val_sweep_df.head(10).round(4))
proposed_val_sweep_df.to_csv(PROPOSED_VAL_SWEEP_PATH, index=False)

best_threshold_row = proposed_val_sweep_df.sort_values("iou", ascending=False).iloc[0]
PROPOSED_BEST_THRESHOLD = float(best_threshold_row["threshold"])

print("Best validation threshold:", PROPOSED_BEST_THRESHOLD)
display(best_threshold_row.to_frame().T.round(4))

ordered = proposed_val_sweep_df.sort_values("threshold")
plt.figure(figsize=(8, 4))
plt.plot(ordered["threshold"], ordered["iou"], marker="o", label="IoU")
plt.plot(ordered["threshold"], ordered["f1"], marker="o", label="F1")
plt.xlabel("Threshold")
plt.ylabel("Score")
plt.title("Proposed Model Validation Threshold Sweep")
plt.legend()
plt.grid(True)
plt.show()
```

---

## NOTEBOOK CELL 32 — CODE
### Cell 18 — Evaluate Validation + Test (2000 images)

```python
proposed_val_results = evaluate_model_global(
    eval_model,
    val_loader_proposed_full,
    criterion,
    threshold=PROPOSED_BEST_THRESHOLD,
    split_name="Validation",
)

proposed_test_results = evaluate_model_global(
    eval_model,
    test_loader_proposed_full,
    criterion,
    threshold=PROPOSED_BEST_THRESHOLD,
    split_name="Test",
)

print("\nTest set size:", len(test_dataset), "samples")
print("Test loader batches:", len(test_loader_proposed_full))
```

---

## NOTEBOOK CELL 33 — CODE
### Cell 19 — Visualize Test Predictions

```python
visualize_predictions(
    eval_model,
    test_loader_proposed_full,
    threshold=PROPOSED_BEST_THRESHOLD,
    max_samples=8,
)
```

---

## NOTEBOOK CELL 34 — CODE
### Cell 20 — Save Final Results

```python
proposed_results_df = pd.DataFrame([
    {
        "model": "LocalGlobal ResNet34 + SwinV2-T Attention Fusion FPN",
        "split": "validation",
        "threshold": PROPOSED_BEST_THRESHOLD,
        **proposed_val_results,
    },
    {
        "model": "LocalGlobal ResNet34 + SwinV2-T Attention Fusion FPN",
        "split": "test",
        "threshold": PROPOSED_BEST_THRESHOLD,
        **proposed_test_results,
    },
])

proposed_summary_df = pd.DataFrame([
    {
        "Model": "LocalGlobal ResNet34 + SwinV2-T",
        "Split": "Validation",
        "Threshold": PROPOSED_BEST_THRESHOLD,
        "IoU": proposed_val_results["iou"],
        "F1": proposed_val_results["f1"],
        "Precision": proposed_val_results["precision"],
        "Recall": proposed_val_results["recall"],
        "Accuracy": proposed_val_results["accuracy"],
        "Loss": proposed_val_results["loss"],
    },
    {
        "Model": "LocalGlobal ResNet34 + SwinV2-T",
        "Split": "Test",
        "Threshold": PROPOSED_BEST_THRESHOLD,
        "IoU": proposed_test_results["iou"],
        "F1": proposed_test_results["f1"],
        "Precision": proposed_test_results["precision"],
        "Recall": proposed_test_results["recall"],
        "Accuracy": proposed_test_results["accuracy"],
        "Loss": proposed_test_results["loss"],
    },
])

proposed_results_df.to_csv(PROPOSED_RESULTS_PATH, index=False)
proposed_summary_df.to_csv(PROPOSED_SUMMARY_PATH, index=False)

display(proposed_summary_df.round(4))

print("Saved:")
print(PROPOSED_RESULTS_PATH)
print(PROPOSED_SUMMARY_PATH)
print(PROPOSED_VAL_SWEEP_PATH)

EVAL_ZIP = Path("/kaggle/working/mlcd_stage5_evaluation_outputs.zip")
with zipfile.ZipFile(EVAL_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for path in [PROPOSED_RESULTS_PATH, PROPOSED_SUMMARY_PATH, PROPOSED_VAL_SWEEP_PATH]:
        if path.exists():
            zf.write(path, arcname=path.name)
            print("Added to zip:", path.name)

print("Created:", EVAL_ZIP)
print("Download from Kaggle Output panel:", EVAL_ZIP.name)

try:
    display(FileLink(str(EVAL_ZIP)))
except NameError:
    from IPython.display import FileLink
    display(FileLink(str(EVAL_ZIP)))
```

---

## Quick troubleshooting

| Problem | Fix |
|---------|-----|
| `Could not find MLCD dataset root` | Attach the MLCD dataset and rerun Cell 5 |
| `Could not find proposed checkpoint` | Attach `mlcd_stage4_proposed_outputs`, rerun Cell 4 |
| CUDA out of memory | In Cell 13, change `BATCH_SIZE_PROPOSED_FULL = 8` to `4` |
| Swin download fails | Turn Internet ON in notebook settings |
| `NameError` on a variable | You skipped a cell above — rerun from Cell 1 |

## Reference numbers from your training run

- Best validation IoU during training: **0.7743**
- ResNet34 baseline test IoU (already measured): **0.6985**

Your Stage 5 **test IoU** is the primary metric for the results table.
