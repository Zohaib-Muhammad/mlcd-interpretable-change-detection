# MLCD Phase 7 — Ablation Study (Copy-Paste Kaggle Notebook)

**Status: Complete (June 2026)** — all four variants run; canonical results in [`results/tables/phase7_ablation_summary.csv`](../results/tables/phase7_ablation_summary.csv) and Fig. 2 in [`results/figures/fig2_ablation_bar_chart.png`](../results/figures/fig2_ablation_bar_chart.png).

Use this file in a **brand-new Kaggle notebook**, or upload one of the completed Phase 7 notebooks:

| Notebook | Variants covered |
|----------|------------------|
| [`mlcd-stage7-ablation-local-only.ipynb`](../notebooks/mlcd-stage7-ablation-local-only.ipynb) | `local_only` |
| [`mlcd-stage7-ablation-global-and-full.ipynb`](../notebooks/mlcd-stage7-ablation-global-and-full.ipynb) | `global_only`, `full_attention` |
| [`mlcd-stage7-ablation-concat-fusion.ipynb`](../notebooks/mlcd-stage7-ablation-concat-fusion.ipynb) | `concat_fusion` (final aggregation) |

## Before you start

1. Create a new Kaggle notebook.
2. Set **Settings → Accelerator → GPU T4 x2** (recommended).
3. Turn **Internet ON** (ImageNet / Swin weights on first run).
4. Attach these datasets:
   - Macao Land Change Detection (MLCD) Dataset
   - `mlcd_baseline_essential_files`
   - `mlcd_resnet50_outputs`
   - `mlcd_stage4_proposed_outputs` (required for `full_attention` reference eval)
   - `mlcd_stage5_evaluation_outputs` (optional — baseline CSVs)
   - `mlcd_stage6_performance_outputs` (optional — Phase 6 final checkpoint)
5. Paste cells **in order**. Run each cell before the next.

## Ablation variants (one per Kaggle session)

| Session | `ABLATION_VARIANT` | Purpose | Train? | **Test IoU (actual)** |
|---------|-------------------|---------|--------|----------------------|
| **0** | `full_attention` | Reference (proposed model) | No — eval Stage 4 checkpoint | **0.7422** |
| **1** | `local_only` | ResNet branch only | Yes — 30 epochs | **0.6842** |
| **2** | `global_only` | Swin branch only | Yes — 30 epochs | **0.7278** |
| **3** | `concat_fusion` | Both branches, concat fusion | Yes — 30 epochs | **0.7394** |

After all sessions, run the **aggregation cell** (last cell) with `RUN_AGGREGATE_ALL_VARIANTS=True` to merge CSVs and build the bar chart.

## Expected runtime

| Step | GPU time |
|------|----------|
| Setup (Cells 1–27) | ~5–10 min |
| Reference eval (`full_attention`, no train) | ~20–30 min |
| Each trainable variant (30 epochs) | ~3.5–5 hr |
| Threshold sweep + test per variant | ~25–35 min |

**Total:** ~3–4 Kaggle GPU sessions (fits plan §10 weeks 3–4).

## What you get at the end

- Per-variant: training history, best checkpoint, val threshold sweep, **single test eval**
- `phase7_ablation_summary.csv` — params, GPU-hours, val IoU, test IoU, threshold
- `phase7_ablation_bar_chart.png` — Fig. 2 for the paper
- `mlcd_stage7_ablation_outputs.zip`

---

## Setup cells (1–27) — copy from Phase 6

**Copy unchanged** from [`STAGE6_PHASE6_KAGGLE_COMPLETE_CELLS.md`](STAGE6_PHASE6_KAGGLE_COMPLETE_CELLS.md):

| Phase 6 cells | Content |
|---------------|---------|
| 1–7A | Install, imports, config, GPU check |
| 8–17 | Artifacts, dataset, label stats, train/val/test loaders |
| 18–19 | Swin backbone selection |
| 20–21 | Original model architecture *(will be replaced by Phase 7 cell 28)* |
| 22–25 | GPU helper, losses, BinaryMetricMeter |
| 26–27 | Batch-size-8 evaluation dataloaders |

**Stop before Phase 6 Cell 28** (Phase 6 configuration). Continue below with Phase 7 cells.

---

## NOTEBOOK CELL 28 — MARKDOWN
### Phase 7 Overview

# MLCD Phase 7: Ablation Study

**Goal:** Quantify local vs global branch contribution and fusion mechanism value  
**Variants:** `local_only` | `global_only` | `concat_fusion` | `full_attention` (reference)  
**Protocol:** Same as Stage 4/5 — 85/15 train/val, threshold on val only, single test pass

---

## NOTEBOOK CELL 29 — CODE
### Ablation-Aware Model Architecture

Replace the Stage 6 `LocalGlobalSwinChangeDetector` cell with this ablation-aware version.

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
        c0 = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(c0)
        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)
        return [c1, c2, c3, c4]


class SwinV2GlobalEncoder(nn.Module):
    def __init__(self, model_name, pretrained=True):
        super().__init__()
        self.model_name = model_name
        self.encoder = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )
        self.channels = [item["num_chs"] for item in self.encoder.feature_info]
        print("Loaded Swin global branch:", model_name)
        print("Swin channels:", self.channels)

    def forward(self, x):
        features = self.encoder(x)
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
            nn.Conv2d(out_channels, 2, kernel_size=1),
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
                align_corners=False,
            )
        weights = self.attention(torch.cat([local_feat, global_feat], dim=1))
        weights = torch.softmax(weights, dim=1)
        fused = weights[:, 0:1] * local_feat + weights[:, 1:2] * global_feat
        fused = self.refine(fused)
        return fused, weights


class ConcatFusionBlock(nn.Module):
    """Naive concat + 1x1 projection — ablation baseline for attention fusion."""

    def __init__(self, local_channels, global_channels, out_channels):
        super().__init__()
        self.local_proj = nn.Conv2d(local_channels, out_channels, kernel_size=1, bias=False)
        self.global_proj = nn.Conv2d(global_channels, out_channels, kernel_size=1, bias=False)
        self.merge = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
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
                align_corners=False,
            )
        fused = self.merge(torch.cat([local_feat, global_feat], dim=1))
        fused = self.refine(fused)
        return fused, None


class SingleBranchBlock(nn.Module):
    """Project one branch to decoder width (local-only or global-only ablation)."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.refine = ConvBNReLU(out_channels, out_channels)

    def forward(self, feat):
        feat = self.proj(feat)
        feat = self.refine(feat)
        return feat, None


def build_fusion_block(branch_mode, fusion_mode, local_ch, global_ch, out_ch):
    if branch_mode == "local_only":
        return SingleBranchBlock(local_ch, out_ch)
    if branch_mode == "global_only":
        return SingleBranchBlock(global_ch, out_ch)
    if fusion_mode == "concat":
        return ConcatFusionBlock(local_ch, global_ch, out_ch)
    return AttentionFusionBlock(local_ch, global_ch, out_ch)


class AblationLocalGlobalChangeDetector(nn.Module):
    """
    branch_mode: both | local_only | global_only
    fusion_mode: attention | concat  (only used when branch_mode=both)
    """

    def __init__(
        self,
        swin_model_name,
        decoder_channels=128,
        use_pretrained=True,
        branch_mode="both",
        fusion_mode="attention",
    ):
        super().__init__()
        self.branch_mode = branch_mode
        self.fusion_mode = fusion_mode

        local_channels = [64, 128, 256, 512]

        if branch_mode in ("both", "local_only"):
            self.local_encoder = ResNet34LocalEncoder(use_pretrained=use_pretrained)
        else:
            self.local_encoder = None

        if branch_mode in ("both", "global_only"):
            self.global_encoder = SwinV2GlobalEncoder(
                model_name=swin_model_name,
                pretrained=use_pretrained,
            )
            global_channels = self.global_encoder.channels
        else:
            self.global_encoder = None
            global_channels = [96, 192, 384, 768]  # placeholder for block init

        self.fuse1 = build_fusion_block(branch_mode, fusion_mode, local_channels[0], global_channels[0], decoder_channels)
        self.fuse2 = build_fusion_block(branch_mode, fusion_mode, local_channels[1], global_channels[1], decoder_channels)
        self.fuse3 = build_fusion_block(branch_mode, fusion_mode, local_channels[2], global_channels[2], decoder_channels)
        self.fuse4 = build_fusion_block(branch_mode, fusion_mode, local_channels[3], global_channels[3], decoder_channels)

        self.smooth3 = ConvBNReLU(decoder_channels, decoder_channels)
        self.smooth2 = ConvBNReLU(decoder_channels, decoder_channels)
        self.smooth1 = ConvBNReLU(decoder_channels, decoder_channels)

        self.segmentation_head = nn.Sequential(
            ConvBNReLU(decoder_channels, 64),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBNReLU(64, 32),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBNReLU(32, 16),
            nn.Conv2d(16, 1, kernel_size=1),
        )

    # FPN grid for 256×256 input (matches ResNet34 local branch in full model)
    FPN_SPATIAL_SIZES = [(64, 64), (32, 32), (16, 16), (8, 8)]

    def _fuse_scale(self, fuse_block, local_diff, global_diff, scale_idx=0):
        if self.branch_mode == "local_only":
            return fuse_block(local_diff)
        if self.branch_mode == "global_only":
            target_size = self.FPN_SPATIAL_SIZES[scale_idx]
            if global_diff.shape[-2:] != target_size:
                global_diff = F.interpolate(
                    global_diff,
                    size=target_size,
                    mode="bilinear",
                    align_corners=False,
                )
            return fuse_block(global_diff)
        return fuse_block(local_diff, global_diff)

    def forward(self, A, B, return_attention=False):
        local_diffs = None
        global_diffs = None

        if self.local_encoder is not None:
            local_A = self.local_encoder(A)
            local_B = self.local_encoder(B)
            local_diffs = [torch.abs(a - b) for a, b in zip(local_A, local_B)]

        if self.global_encoder is not None:
            global_A = self.global_encoder(A)
            global_B = self.global_encoder(B)
            global_diffs = [torch.abs(a - b) for a, b in zip(global_A, global_B)]

        if self.branch_mode == "local_only":
            f1, w1 = self._fuse_scale(self.fuse1, local_diffs[0], None, 0)
            f2, w2 = self._fuse_scale(self.fuse2, local_diffs[1], None, 1)
            f3, w3 = self._fuse_scale(self.fuse3, local_diffs[2], None, 2)
            f4, w4 = self._fuse_scale(self.fuse4, local_diffs[3], None, 3)
        elif self.branch_mode == "global_only":
            f1, w1 = self._fuse_scale(self.fuse1, None, global_diffs[0], 0)
            f2, w2 = self._fuse_scale(self.fuse2, None, global_diffs[1], 1)
            f3, w3 = self._fuse_scale(self.fuse3, None, global_diffs[2], 2)
            f4, w4 = self._fuse_scale(self.fuse4, None, global_diffs[3], 3)
        else:
            f1, w1 = self._fuse_scale(self.fuse1, local_diffs[0], global_diffs[0], 0)
            f2, w2 = self._fuse_scale(self.fuse2, local_diffs[1], global_diffs[1], 1)
            f3, w3 = self._fuse_scale(self.fuse3, local_diffs[2], global_diffs[2], 2)
            f4, w4 = self._fuse_scale(self.fuse4, local_diffs[3], global_diffs[3], 3)

        p4 = f4
        p3 = f3 + F.interpolate(p4, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        p3 = self.smooth3(p3)
        p2 = f2 + F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.smooth2(p2)
        p1 = f1 + F.interpolate(p2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        p1 = self.smooth1(p1)
        logits = self.segmentation_head(p1)

        if return_attention:
            return logits, {"attention": [w1, w2, w3, w4]}
        return logits


ABLATION_VARIANT_INFO = {
    "full_attention": {
        "branch_mode": "both",
        "fusion_mode": "attention",
        "label": "Full model (attention fusion)",
        "train_from_scratch": False,
    },
    "local_only": {
        "branch_mode": "local_only",
        "fusion_mode": "attention",
        "label": "ResNet branch only",
        "train_from_scratch": True,
    },
    "global_only": {
        "branch_mode": "global_only",
        "fusion_mode": "attention",
        "label": "Swin branch only",
        "train_from_scratch": True,
    },
    "concat_fusion": {
        "branch_mode": "both",
        "fusion_mode": "concat",
        "label": "Concat fusion (no attention)",
        "train_from_scratch": True,
    },
}

print("Ablation architecture ready.")
print("Variants:", list(ABLATION_VARIANT_INFO.keys()))
```

---

## NOTEBOOK CELL 30 — MARKDOWN
### Phase 7 Configuration

## Phase 7 — Configuration

**Change `ABLATION_VARIANT` between Kaggle sessions.** Keep other settings fixed for fair comparison.

---

## NOTEBOOK CELL 31 — CODE
### Phase 7 Configuration

```python
# ============================================================
# CHANGE THIS BETWEEN SESSIONS
# ============================================================
ABLATION_VARIANT = "global_only"
# Options: full_attention | local_only | global_only | concat_fusion
# Progress: local_only done (test IoU 0.6842). Next runs: full_attention, global_only, concat_fusion.

RUN_TRAINING = True              # False for full_attention reference eval
RUN_THRESHOLD_SWEEP = True
RUN_TEST_EVAL = True
RUN_AGGREGATE_ALL_VARIANTS = False  # True only on LAST session (all 4 variants in summary)

# Training (match Stage 4 full training)
ABLATION_EPOCHS = 30
ABLATION_LR = 5e-5
ABLATION_WEIGHT_DECAY = 1e-4
ABLATION_GRAD_CLIP = 1.0
TRAIN_THRESHOLD = 0.45           # Epoch metrics only (same as Stage 4)
SCHEDULER_PATIENCE = 4

# Optional smoke test (set EPOCHS=2, MAX_TRAIN_BATCHES=20 before full run)
SMOKE_TEST = False
MAX_TRAIN_BATCHES = None if not SMOKE_TEST else 20
MAX_VAL_BATCHES = None if not SMOKE_TEST else 10
if SMOKE_TEST:
    ABLATION_EPOCHS = 2

PROPOSED_DECODER_CHANNELS = 128

# Reference numbers (Stage 5 — used if full_attention checkpoint missing)
STAGE5_FULL_REFERENCE = {
    "val_iou": 0.7784,
    "test_iou": 0.7422,
    "test_f1": 0.8520,
    "threshold": 0.65,
    "params_m": 50.4,
    "train_gpu_hours": 3.5,
}

PHASE7_OUTPUT_DIR = Path("/kaggle/working/mlcd_stage7_ablation")
PHASE7_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

KNOWN_VARIANTS = list(ABLATION_VARIANT_INFO.keys())


def restore_prior_phase7_outputs():
    """Merge prior ablation CSVs/checkpoints from attached mlcd_stage7_ablation_outputs."""
    restored_any = False

    for zip_path in Path("/kaggle/input").rglob("mlcd_stage7_ablation_outputs.zip"):
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(PHASE7_OUTPUT_DIR)
        print("Extracted prior zip:", zip_path)
        restored_any = True
        break

    for summary_path in sorted(Path("/kaggle/input").rglob("phase7_ablation_summary.csv")):
        if "/kaggle/working/" in str(summary_path).replace("\\", "/"):
            continue
        prior_root = summary_path.parent
        dest_summary = PHASE7_OUTPUT_DIR / "phase7_ablation_summary.csv"
        prior_df = pd.read_csv(summary_path)
        if dest_summary.exists():
            merged = pd.concat([pd.read_csv(dest_summary), prior_df], ignore_index=True)
            merged = merged.drop_duplicates(subset=["variant"], keep="last")
            merged.to_csv(dest_summary, index=False)
        else:
            shutil.copy2(summary_path, dest_summary)
        print("Merged master summary from:", summary_path)
        restored_any = True

        for name in KNOWN_VARIANTS:
            src_dir = prior_root / name
            if not src_dir.is_dir():
                continue
            dst_dir = PHASE7_OUTPUT_DIR / name
            if dst_dir.exists():
                continue
            shutil.copytree(src_dir, dst_dir)
            print("Restored variant folder:", name)

    nested = PHASE7_OUTPUT_DIR / "mlcd_stage7_ablation"
    if nested.is_dir():
        for item in nested.iterdir():
            target = PHASE7_OUTPUT_DIR / item.name
            if item.is_dir() and not target.exists():
                shutil.copytree(item, target)
            elif item.is_file() and not target.exists():
                shutil.copy2(item, target)
        restored_any = True

    if restored_any and (PHASE7_OUTPUT_DIR / "phase7_ablation_summary.csv").exists():
        print("Current master summary:")
        display(pd.read_csv(PHASE7_OUTPUT_DIR / "phase7_ablation_summary.csv"))
    elif not restored_any:
        print("No prior Phase 7 outputs found (optional: attach mlcd_stage7_ablation_outputs).")


restore_prior_phase7_outputs()

variant_meta = ABLATION_VARIANT_INFO[ABLATION_VARIANT]
if ABLATION_VARIANT == "full_attention":
    RUN_TRAINING = False

variant_slug = ABLATION_VARIANT
PHASE7_VARIANT_DIR = PHASE7_OUTPUT_DIR / variant_slug
PHASE7_VARIANT_DIR.mkdir(parents=True, exist_ok=True)

PHASE7_BEST_PATH = PHASE7_VARIANT_DIR / f"phase7_{variant_slug}_best.pth"
PHASE7_LAST_PATH = PHASE7_VARIANT_DIR / f"phase7_{variant_slug}_last.pth"
PHASE7_HISTORY_PATH = PHASE7_VARIANT_DIR / f"phase7_{variant_slug}_history.csv"
PHASE7_VAL_SWEEP_PATH = PHASE7_VARIANT_DIR / f"phase7_{variant_slug}_val_threshold_sweep.csv"
PHASE7_TEST_PATH = PHASE7_VARIANT_DIR / f"phase7_{variant_slug}_test_results.csv"
PHASE7_VARIANT_SUMMARY_PATH = PHASE7_VARIANT_DIR / f"phase7_{variant_slug}_summary.csv"
PHASE7_MASTER_SUMMARY_PATH = PHASE7_OUTPUT_DIR / "phase7_ablation_summary.csv"
PHASE7_BAR_CHART_PATH = PHASE7_OUTPUT_DIR / "phase7_ablation_bar_chart.png"
PHASE7_ZIP_PATH = PHASE7_OUTPUT_DIR / "mlcd_stage7_ablation_outputs.zip"

print("Variant:", ABLATION_VARIANT, "—", variant_meta["label"])
print("Branch mode:", variant_meta["branch_mode"], "| Fusion:", variant_meta["fusion_mode"])
print("Run training:", RUN_TRAINING)
print("Output dir:", PHASE7_VARIANT_DIR)
```

---

## NOTEBOOK CELL 32 — CODE
### Pos Weight + Build Model

```python
changed_pixels_train = int(train_df["changed_pixels"].sum())
unchanged_pixels_train = int(train_df["unchanged_pixels"].sum())
pos_weight_value = unchanged_pixels_train / max(changed_pixels_train, 1)
pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=DEVICE)

criterion = BCEDiceLoss(
    pos_weight=pos_weight,
    bce_weight=0.5,
    dice_weight=0.5,
)


def build_ablation_model(variant=ABLATION_VARIANT):
    meta = ABLATION_VARIANT_INFO[variant]
    return AblationLocalGlobalChangeDetector(
        swin_model_name=SWIN_MODEL_NAME,
        decoder_channels=PROPOSED_DECODER_CHANNELS,
        use_pretrained=True,
        branch_mode=meta["branch_mode"],
        fusion_mode=meta["fusion_mode"],
    ).to(DEVICE)


def count_params_m(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


gc.collect()
torch.cuda.empty_cache()

ablation_model = build_ablation_model()
param_count_m = count_params_m(ablation_model)
print(f"Parameters: {param_count_m:.2f}M")
print(get_gpu_memory_string())

# Forward smoke test
_smoke = next(iter(val_loader_proposed_full))
with amp_autocast(USE_AMP):
    _logits = ablation_model(
        _smoke["A"][:1].to(DEVICE),
        _smoke["B"][:1].to(DEVICE),
    )
print("Forward smoke test passed. Logits:", tuple(_logits.shape))
```

---

## NOTEBOOK CELL 33 — CODE
### Training Functions

```python
PHASE7_SCALER = make_grad_scaler(USE_AMP)


def train_one_epoch_ablation(model, loader, optimizer, criterion, epoch, max_batches=None):
    model.train()
    running_loss = 0.0
    meter = BinaryMetricMeter(threshold=TRAIN_THRESHOLD)
    total_batches = len(loader) if max_batches is None else min(len(loader), max_batches)

    progress = tqdm(
        enumerate(loader),
        total=total_batches,
        desc=f"Ablation Epoch {epoch} Train [{ABLATION_VARIANT}]",
        leave=True,
    )

    completed = 0
    for batch_idx, batch in progress:
        if max_batches is not None and batch_idx >= max_batches:
            break

        A = batch["A"].to(DEVICE, non_blocking=True)
        B = batch["B"].to(DEVICE, non_blocking=True)
        masks = batch["mask"].to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with amp_autocast(USE_AMP):
            logits = model(A, B)
            loss, _ = criterion(logits, masks)

        PHASE7_SCALER.scale(loss).backward()
        PHASE7_SCALER.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), ABLATION_GRAD_CLIP)
        PHASE7_SCALER.step(optimizer)
        PHASE7_SCALER.update()

        meter.update(logits.detach(), masks)
        running_loss += loss.item()
        completed += 1
        metrics = meter.compute()
        progress.set_postfix({"loss": running_loss / completed, "iou": metrics["iou"]})

    return {"loss": running_loss / max(completed, 1), **meter.compute()}


@torch.no_grad()
def validate_one_epoch_ablation(model, loader, criterion, epoch, max_batches=None):
    model.eval()
    running_loss = 0.0
    meter = BinaryMetricMeter(threshold=TRAIN_THRESHOLD)
    total_batches = len(loader) if max_batches is None else min(len(loader), max_batches)

    progress = tqdm(
        enumerate(loader),
        total=total_batches,
        desc=f"Ablation Epoch {epoch} Val [{ABLATION_VARIANT}]",
        leave=True,
    )

    completed = 0
    for batch_idx, batch in progress:
        if max_batches is not None and batch_idx >= max_batches:
            break

        A = batch["A"].to(DEVICE, non_blocking=True)
        B = batch["B"].to(DEVICE, non_blocking=True)
        masks = batch["mask"].to(DEVICE, non_blocking=True)

        with amp_autocast(USE_AMP):
            logits = model(A, B)
            loss, _ = criterion(logits, masks)

        meter.update(logits, masks)
        running_loss += loss.item()
        completed += 1

    return {"loss": running_loss / max(completed, 1), **meter.compute()}


@torch.no_grad()
def evaluate_loader_probs(model, loader, criterion, threshold=0.5, split_name="Eval"):
    model.eval()
    running_loss = 0.0
    meter = BinaryMetricMeter(threshold=threshold)
    completed = 0

    for batch in tqdm(loader, desc=f"{split_name} @ {threshold:.2f}"):
        A = batch["A"].to(DEVICE, non_blocking=True)
        B = batch["B"].to(DEVICE, non_blocking=True)
        masks = batch["mask"].to(DEVICE, non_blocking=True)

        with amp_autocast(USE_AMP):
            logits = model(A, B)
            loss, _ = criterion(logits, masks)

        meter.update(logits, masks)
        running_loss += loss.item()
        completed += 1

    results = {"loss": running_loss / max(completed, 1), **meter.compute()}
    print(f"{split_name}:", format_metrics(results))
    return results


@torch.no_grad()
def streaming_threshold_sweep(model, loader, thresholds=None):
    if thresholds is None:
        thresholds = np.arange(0.05, 0.96, 0.05)

    model.eval()
    meters = {float(th): BinaryMetricMeter(threshold=float(th)) for th in thresholds}

    for batch in tqdm(loader, desc="Val threshold sweep"):
        A = batch["A"].to(DEVICE, non_blocking=True)
        B = batch["B"].to(DEVICE, non_blocking=True)
        masks = batch["mask"].to(DEVICE, non_blocking=True)

        with amp_autocast(USE_AMP):
            logits = model(A, B)

        for meter in meters.values():
            meter.update(logits, masks)

    rows = [{"threshold": th, **meter.compute()} for th, meter in meters.items()]
    return pd.DataFrame(rows).sort_values("iou", ascending=False).reset_index(drop=True)


print("Phase 7 training/eval helpers ready.")
```

---

## NOTEBOOK CELL 34 — MARKDOWN
### Session — Train Ablation Variant

## Train selected variant (skip for `full_attention`)

30 epochs, AdamW, ReduceLROnPlateau — same protocol as Stage 4.

---

## NOTEBOOK CELL 35 — CODE
### Train Ablation Variant

```python
training_gpu_hours = 0.0
best_val_iou = -1.0
best_epoch = 0
history_rows = []

if not RUN_TRAINING:
    print("Skipping training (RUN_TRAINING=False).")
else:
    gc.collect()
    torch.cuda.empty_cache()

    ablation_model = build_ablation_model()
    param_count_m = count_params_m(ablation_model)

    optimizer = torch.optim.AdamW(
        ablation_model.parameters(),
        lr=ABLATION_LR,
        weight_decay=ABLATION_WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=SCHEDULER_PATIENCE,
    )

    train_start = time.time()

    for epoch in range(1, ABLATION_EPOCHS + 1):
        epoch_start = time.time()

        train_metrics = train_one_epoch_ablation(
            ablation_model,
            train_loader_proposed_full,
            optimizer,
            criterion,
            epoch,
            max_batches=MAX_TRAIN_BATCHES,
        )
        val_metrics = validate_one_epoch_ablation(
            ablation_model,
            val_loader_proposed_full,
            criterion,
            epoch,
            max_batches=MAX_VAL_BATCHES,
        )
        scheduler.step(val_metrics["iou"])

        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "lr": current_lr,
            "epoch_time_sec": epoch_time,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history_rows.append(row)

        print(
            f"\nEpoch {epoch}/{ABLATION_EPOCHS} | {epoch_time:.1f}s | LR {current_lr:.2e}\n"
            f"Train IoU {train_metrics['iou']:.4f} | Val IoU {val_metrics['iou']:.4f}"
        )

        if val_metrics["iou"] > best_val_iou:
            best_val_iou = val_metrics["iou"]
            best_epoch = epoch
            torch.save(
                {
                    "variant": ABLATION_VARIANT,
                    "branch_mode": variant_meta["branch_mode"],
                    "fusion_mode": variant_meta["fusion_mode"],
                    "epoch": epoch,
                    "best_val_iou": best_val_iou,
                    "params_m": param_count_m,
                    "model_state_dict": ablation_model.state_dict(),
                },
                PHASE7_BEST_PATH,
            )
            print(f"Saved best checkpoint: val IoU {best_val_iou:.4f}")

        torch.save(
            {
                "variant": ABLATION_VARIANT,
                "epoch": epoch,
                "model_state_dict": ablation_model.state_dict(),
            },
            PHASE7_LAST_PATH,
        )

    training_gpu_hours = (time.time() - train_start) / 3600.0

    history_df = pd.DataFrame(history_rows)
    history_df.to_csv(PHASE7_HISTORY_PATH, index=False)
    print(f"\nTraining complete. GPU-hours: {training_gpu_hours:.2f}")
    print(f"Best val IoU: {best_val_iou:.4f} @ epoch {best_epoch}")
    display(history_df.tail(5).round(4))
```

---

## NOTEBOOK CELL 36 — CODE
### Load Best Checkpoint (Train or Reference)

```python
def load_best_checkpoint_for_eval():
    global ablation_model, best_val_iou, best_epoch, param_count_m, training_gpu_hours

    if ABLATION_VARIANT == "full_attention":
        # Prefer Stage 4/6 checkpoint for exact reference match
        checkpoint_candidates = [
            Path("/kaggle/working/mlcd_stage6_performance/local_global_resnet34_swinv2_phase6_finetune_best.pth"),
            ARTIFACT_DIR / "local_global_resnet34_swinv2_full_best.pth",
            Path("/kaggle/working/mlcd_stage4_local_global/local_global_resnet34_swinv2_full_best.pth"),
        ]
        ckpt_path = next((p for p in checkpoint_candidates if p.exists()), None)

        ablation_model = build_ablation_model("full_attention")
        param_count_m = count_params_m(ablation_model)

        if ckpt_path is not None:
            ckpt = torch.load(ckpt_path, map_location=DEVICE)
            ablation_model.load_state_dict(ckpt["model_state_dict"], strict=True)
            best_val_iou = float(ckpt.get("best_val_iou", STAGE5_FULL_REFERENCE["val_iou"]))
            best_epoch = int(ckpt.get("epoch", 0))
            training_gpu_hours = STAGE5_FULL_REFERENCE["train_gpu_hours"]
            print("Loaded reference checkpoint:", ckpt_path)
        else:
            print("Reference checkpoint not found — using Stage 5 published numbers only.")
            best_val_iou = STAGE5_FULL_REFERENCE["val_iou"]
            best_epoch = 0
            training_gpu_hours = STAGE5_FULL_REFERENCE["train_gpu_hours"]
            if RUN_THRESHOLD_SWEEP or RUN_TEST_EVAL:
                raise FileNotFoundError(
                    "Attach mlcd_stage4_proposed_outputs for full_attention eval."
                )
        return

    if not PHASE7_BEST_PATH.exists():
        raise FileNotFoundError(f"Missing checkpoint: {PHASE7_BEST_PATH}. Run training first.")

    ckpt = torch.load(PHASE7_BEST_PATH, map_location=DEVICE)
    ablation_model = build_ablation_model()
    ablation_model.load_state_dict(ckpt["model_state_dict"])
    best_val_iou = float(ckpt.get("best_val_iou", -1))
    best_epoch = int(ckpt.get("epoch", 0))
    param_count_m = float(ckpt.get("params_m", count_params_m(ablation_model)))

ablation_model.eval()
load_best_checkpoint_for_eval()
print(f"Eval model ready | params {param_count_m:.2f}M | best val IoU {best_val_iou:.4f}")
print(get_gpu_memory_string())
```

---

## NOTEBOOK CELL 37 — CODE
### Validation Threshold Sweep + Test Evaluation

```python
best_threshold = STAGE5_FULL_REFERENCE["threshold"]
val_sweep_df = None
val_at_best = None
test_results = None

if RUN_THRESHOLD_SWEEP:
    val_sweep_df = streaming_threshold_sweep(ablation_model, val_loader_proposed_full)
    val_sweep_df.to_csv(PHASE7_VAL_SWEEP_PATH, index=False)

    best_threshold = float(val_sweep_df.iloc[0]["threshold"])
    display(val_sweep_df.head(8).round(4))

    val_at_best = evaluate_loader_probs(
        ablation_model,
        val_loader_proposed_full,
        criterion,
        threshold=best_threshold,
        split_name="Validation (best threshold)",
    )
    print("Selected threshold (validation only):", best_threshold)
else:
    print("Skipping threshold sweep.")

if RUN_TEST_EVAL:
    print("\n=== OFFICIAL TEST EVAL (single pass) ===")
    test_results = evaluate_loader_probs(
        ablation_model,
        test_loader_proposed_full,
        criterion,
        threshold=best_threshold,
        split_name="Test",
    )
else:
    print("Skipping test eval.")
```

---

## NOTEBOOK CELL 38 — CODE
### Save Variant Summary + Append to Master Table

```python
variant_summary = {
    "variant": ABLATION_VARIANT,
    "label": variant_meta["label"],
    "branch_mode": variant_meta["branch_mode"],
    "fusion_mode": variant_meta["fusion_mode"],
    "params_m": round(param_count_m, 2),
    "train_epochs": 0 if not RUN_TRAINING else ABLATION_EPOCHS,
    "train_gpu_hours": round(training_gpu_hours, 2),
    "best_epoch": best_epoch,
    "best_val_iou_train_threshold": round(best_val_iou, 4),
    "best_val_iou": round(val_at_best["iou"], 4) if val_at_best else round(best_val_iou, 4),
    "best_threshold": best_threshold,
    "test_iou": round(test_results["iou"], 4) if test_results else None,
    "test_f1": round(test_results["f1"], 4) if test_results else None,
    "test_precision": round(test_results["precision"], 4) if test_results else None,
    "test_recall": round(test_results["recall"], 4) if test_results else None,
    "test_accuracy": round(test_results["accuracy"], 4) if test_results else None,
}

# For full_attention without re-eval, fall back to Stage 5 reference
if ABLATION_VARIANT == "full_attention" and test_results is None:
    variant_summary.update({
        "best_val_iou": STAGE5_FULL_REFERENCE["val_iou"],
        "best_threshold": STAGE5_FULL_REFERENCE["threshold"],
        "test_iou": STAGE5_FULL_REFERENCE["test_iou"],
        "test_f1": STAGE5_FULL_REFERENCE["test_f1"],
        "params_m": STAGE5_FULL_REFERENCE["params_m"],
        "train_gpu_hours": STAGE5_FULL_REFERENCE["train_gpu_hours"],
        "note": "Stage 5 reference (no re-eval)",
    })

variant_summary_df = pd.DataFrame([variant_summary])
variant_summary_df.to_csv(PHASE7_VARIANT_SUMMARY_PATH, index=False)
display(variant_summary_df.round(4))

# Append / update master summary
if PHASE7_MASTER_SUMMARY_PATH.exists():
    master_df = pd.read_csv(PHASE7_MASTER_SUMMARY_PATH)
    master_df = master_df[master_df["variant"] != ABLATION_VARIANT]
    master_df = pd.concat([master_df, variant_summary_df], ignore_index=True)
else:
    master_df = variant_summary_df.copy()

master_df = master_df.sort_values("test_iou", ascending=False, na_position="last")
master_df.to_csv(PHASE7_MASTER_SUMMARY_PATH, index=False)

print("Saved variant summary:", PHASE7_VARIANT_SUMMARY_PATH)
print("Updated master summary:", PHASE7_MASTER_SUMMARY_PATH)
display(master_df.round(4))
```

---

## NOTEBOOK CELL 39 — CODE
### Ablation Bar Chart + Zip Export

```python
if RUN_AGGREGATE_ALL_VARIANTS and PHASE7_MASTER_SUMMARY_PATH.exists():
    plot_df = pd.read_csv(PHASE7_MASTER_SUMMARY_PATH).dropna(subset=["test_iou"])

    if len(plot_df) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].bar(plot_df["label"], plot_df["test_iou"], color="steelblue")
        axes[0].set_ylabel("Test IoU")
        axes[0].set_title("Phase 7 Ablation — Test IoU")
        axes[0].set_ylim(0.0, max(0.85, plot_df["test_iou"].max() + 0.05))
        axes[0].tick_params(axis="x", rotation=20)

        axes[1].bar(plot_df["label"], plot_df["test_f1"], color="darkorange")
        axes[1].set_ylabel("Test F1")
        axes[1].set_title("Phase 7 Ablation — Test F1")
        axes[1].tick_params(axis="x", rotation=20)

        plt.tight_layout()
        plt.savefig(PHASE7_BAR_CHART_PATH, dpi=150, bbox_inches="tight")
        plt.show()
        print("Saved bar chart:", PHASE7_BAR_CHART_PATH)
    else:
        print("Need ≥2 variants in master summary for bar chart.")

    with zipfile.ZipFile(PHASE7_ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in PHASE7_OUTPUT_DIR.rglob("*"):
            if path.is_file() and path.suffix in {".csv", ".pth", ".png"}:
                zf.write(path, arcname=path.relative_to(PHASE7_OUTPUT_DIR.parent))

    print("Saved zip:", PHASE7_ZIP_PATH)
    try:
        display(FileLink(str(PHASE7_ZIP_PATH)))
    except Exception:
        pass
else:
    print("Run all variants first, then set RUN_AGGREGATE_ALL_VARIANTS=True.")
```

---

## Kaggle session checklist

| # | Set `ABLATION_VARIANT` | `RUN_TRAINING` | Test IoU (actual) |
|---|------------------------|----------------|-------------------|
| 0 | `full_attention` | False | **0.7422** |
| 1 | `local_only` | True | **0.6842** |
| 2 | `global_only` | True | **0.7278** |
| 3 | `concat_fusion` | True | **0.7394** |

After session 3, re-run **Cell 39** with `RUN_AGGREGATE_ALL_VARIANTS=True` (or use the concat-fusion notebook with this pre-set).

## Ablation results (completed)

| Variant | Params (M) | GPU-hrs | Val IoU | Test IoU | Threshold |
|---------|------------|---------|---------|----------|-----------|
| Full (attention) | 50.43 | 3.50 | 0.7784 | **0.7422** | 0.65 |
| Concat fusion | 50.43 | 3.40 | 0.7748 | **0.7394** | 0.70 |
| Global only | 28.89 | 2.76 | 0.7713 | **0.7278** | 0.60 |
| Local only | 22.54 | 1.68 | 0.7231 | **0.6842** | 0.70 |

Source: [`results/tables/phase7_ablation_summary.csv`](../results/tables/phase7_ablation_summary.csv)

## Quick troubleshooting

| Problem | Fix |
|---------|-----|
| CUDA OOM on `concat_fusion` / dual branch | Set `BATCH_SIZE_PROPOSED_FULL = 4` in setup cell |
| Session timeout (9 hr) | Save notebook; resume from last epoch using `PHASE7_LAST_PATH` |
| `full_attention` strict load error | Ensure `branch_mode=both`, `fusion_mode=attention` matches Stage 4 |
| Global-only val IoU very low early | Normal — Swin-only lacks fine boundaries; let full 30 epochs finish |
| Want faster ablation | Set `ABLATION_EPOCHS = 20` (note reduced training budget in the paper methods if used) |

## Key findings

1. **Global branch carries more test-set signal than local** — `global_only` (0.7278) beats `local_only` (0.6842) by **+4.36 IoU**; local ResNet alone is insufficient for MLCD.
2. **Dual-branch fusion adds value** — `full_attention` (0.7422) beats `global_only` by **+1.44 IoU** and `local_only` by **+5.80 IoU**.
3. **Attention fusion beats naive concat** — `full_attention` beats `concat_fusion` (0.7394) by **+0.28 IoU** at the same param count (~50.4M).
4. **Stage 5 reproducibility** — `full_attention` reference eval matches official Stage 5 test IoU (**0.7422** @ threshold 0.65).
