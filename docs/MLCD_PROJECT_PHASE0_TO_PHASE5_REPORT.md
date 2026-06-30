# MLCD Research Project — Complete Report (Phase 0 → Phase 5)

**Project Title:** Deep Learning Based Remote Sensing Change Detection Using Local and Global Feature Extraction  

**Author:** Zohaib Muhammad (MS Computer Science, Government College University Faisalabad)  

**Dataset:** MLCD — Macao Land Change Detection  

**Platform:** Kaggle Notebooks (GPU: Tesla T4 / P100)  

**Report Status:** Covers all work completed through **Stage 5 (Final Test Evaluation)**  

**Date:** June 2026  

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Project Goals and Research Scope](#2-project-goals-and-research-scope)
3. [Environment and Reproducibility](#3-environment-and-reproducibility)
4. [Phase 0 — Project Setup](#4-phase-0--project-setup)
5. [Stage 1 — Dataset Exploration](#5-stage-1--dataset-exploration)
6. [Stage 2 — ResNet34 Siamese CNN Baseline](#6-stage-2--resnet34-siamese-cnn-baseline)
7. [Stage 3 — ResNet50 Siamese CNN Baseline](#7-stage-3--resnet50-siamese-cnn-baseline)
8. [Stage 4 — Proposed Local–Global Model (CNN + SwinV2)](#8-stage-4--proposed-localglobal-model-cnn--swinv2)
9. [Stage 5 — Final Evaluation on Validation and Test](#9-stage-5--final-evaluation-on-validation-and-test)
10. [Master Results Table](#10-master-results-table)
11. [Qualitative Findings (Visual Analysis)](#11-qualitative-findings-visual-analysis)
12. [Artifacts and Deliverables](#12-artifacts-and-deliverables)
13. [Key Design Decisions](#13-key-design-decisions)
14. [Challenges Encountered and Resolutions](#14-challenges-encountered-and-resolutions)
15. [Summary](#15-summary)

---

## 1. Executive Summary

This project implements a progressive deep learning pipeline for **binary change detection** on the MLCD remote sensing dataset. Work progressed through five structured stages:

| Stage | Focus | Outcome |
|-------|--------|---------|
| **1** | Dataset exploration | Validated 10,199 image triplets; fixed 256×256 resolution; label policy locked |
| **2** | ResNet34 Siamese FPN baseline | Test IoU **69.85%** |
| **3** | ResNet50 Siamese FPN baseline | Test IoU **68.00%** |
| **4** | Proposed ResNet34 + SwinV2-T fusion model | Best validation IoU **77.43%** (30-epoch training) |
| **5** | Independent test evaluation (2,000 images) | Test IoU **74.22%** @ threshold 0.65 |

**Main achievement:** The proposed local–global model improves **test IoU by +4.37 points** over the best CNN baseline (ResNet34), demonstrating that combining **local CNN features** with **global Swin Transformer context** measurably helps change detection on MLCD.

**Primary metric:** IoU (Intersection over Union)  
**Secondary metrics:** F1, Precision, Recall, Accuracy  

---

## 2. Project Goals and Research Scope

### Primary Goal
Detect land-cover changes between two co-registered remote sensing images (Time A and Time B) and produce a pixel-wise change map.

### Research Requirements (Graduate Research)
- Dataset analysis and statistics
- Strong CNN baselines for comparison
- Improved model with local + global feature extraction
- Quantitative evaluation on held-out test set
- Foundation for ablation studies and explainability — **ablation complete** (Phase 7); **interpretability & stratified analysis complete** (Phase 8)

### Original Direction Change
Early exploration considered SAM / EFI-SAM but was abandoned due to:
- Extremely slow training
- High memory usage
- Training instability

The project pivoted to **CNN + Transformer hybrid architectures**, aligned with the research objectives.

---

## 3. Environment and Reproducibility

| Item | Value |
|------|-------|
| **Primary platform** | Kaggle Notebooks |
| **GPUs used** | Tesla T4, Tesla P100 |
| **Local GPU** | Not available |
| **Python** | 3.12 (Kaggle image) |
| **Key libraries** | PyTorch, torchvision, timm, OpenCV, pandas, matplotlib |
| **Mixed precision** | AMP enabled when CUDA available |
| **Random seed** | 42 |
| **DataLoader workers** | 0 (Kaggle stability) |

### Kaggle Dataset Attachments (Final Pipeline)
1. Macao Land Change Detection (MLCD) Dataset  
2. `mlcd_baseline_essential_files`  
3. `mlcd_resnet50_outputs`  
4. `mlcd_stage4_proposed_outputs`  

---

## 4. Phase 0 — Project Setup

**Objective:** Define research direction, dataset access, and development workflow before any modeling.

### Completed
- Defined research scope and evaluation protocol
- Selected MLCD dataset on Kaggle  
  URL: `https://www.kaggle.com/datasets/zohaibmcheema/macao-land-change-detection-mlcd-dataset`
- Established progressive stage-wise pipeline (exploration → baseline → improved model → evaluation)
- Chose IoU as primary metric; F1, Precision, Recall, Accuracy as secondary
- Confirmed Kaggle-first development (no local GPU)
- Documented folder structure and pairing rules for A / B / label images

### Dataset Directory Structure
```
MacaoCD/
└── MacaoCD/
    ├── train/
    │   ├── A/
    │   ├── B/
    │   └── label/
    └── test/
        ├── A/
        ├── B/
        └── label/
```

### Pairing Rule
A sample is used **only if** the same filename exists in all three folders (A, B, label). Incomplete pairs are skipped.

---

## 5. Stage 1 — Dataset Exploration

**Notebook:** `stage1-dataset-exploration-mlcd (2).ipynb`  

**Objective:** Understand dataset structure, label distribution, and class imbalance before training.

### Key Findings

| Metric | Value |
|--------|-------|
| Valid paired samples (total) | **10,199** |
| Train split | **8,199** |
| Test split | **2,000** |
| Skipped incomplete samples | **1** (train sample `12137` — missing B image) |
| Image dimensions | **256 × 256** (all samples same size) |
| Global changed pixel ratio | **29.31%** |
| Global unchanged pixel ratio | **70.69%** |

### Per-Split Change Ratio Statistics

| Split | Mean change ratio | Median change ratio |
|-------|-------------------|---------------------|
| Train | 0.303 | 0.178 |
| Test | 0.252 | 0.109 |

Test set has **slightly lower** average change density than train — relevant for generalization analysis.

### Raw Label Values
| Value | Meaning (policy) | Pixel ratio |
|-------|------------------|-------------|
| 0 | No change | 70.69% |
| 128 | Treated as change (`label > 0`) | 2.47% |
| 255 | Change | 26.83% |

**Decision:** Use **`label > 0` → change** (binary mask). Both 128 and 255 count as changed pixels. Visual inspection confirmed 128 appears in change-related regions; ignoring 128 would discard valid training signal.

### Stage 1 Deliverables
- Dataset summary JSON (`mlcd_dataset_summary.json`)
- Valid samples CSV (`mlcd_valid_samples.csv`)
- Split summary CSV (`mlcd_split_summary.csv`)
- Skipped samples log (`mlcd_skipped_incomplete_samples.csv`)
- Raw label value statistics (`mlcd_raw_label_values.csv`)
- Sample visualizations (A, B, label overlays)
- Written observations on class imbalance and train/test balance

### Stage 1 Conclusion
Dataset is **clean, fixed-size, and ready for PyTorch training** without resizing. No patching required at 256×256 on T4/P100.

---

## 6. Stage 2 — ResNet34 Siamese CNN Baseline

**Notebook:** Embedded in baseline training notebook / `__notebook_source__ (1).ipynb`  

**Objective:** Establish a strong, reproducible CNN baseline using a Siamese encoder + difference + FPN decoder.

### Architecture
```
Image A ──┐
          ├── Shared ResNet34 Encoder ── Feature Difference ── FPN Decoder ── Change Map (1×256×256)
Image B ──┘
```

| Component | Detail |
|-----------|--------|
| Encoder | ResNet34 (ImageNet pretrained), shared weights |
| Fusion | Absolute feature difference at 4 scales |
| Decoder | FPN-style top-down pathway |
| Output | 1-channel logits → sigmoid → binary mask |
| Parameters | ~21M (ResNet34 Siamese) |

### Training Configuration

| Hyperparameter | Value |
|----------------|-------|
| Image size | 256 |
| Batch size | 16 (later 8 in some runs) |
| Optimizer | AdamW |
| Learning rate | 1e-4 → reduced by ReduceLROnPlateau |
| Weight decay | 1e-4 |
| Loss | BCE + Dice (0.5 / 0.5), pos-weighted BCE |
| Epochs | 30 |
| Train / Val split | 85% / 15% stratified from train split |
| Train samples | 6,970 |
| Val samples | 1,229 |
| Augmentation | Horizontal flip, vertical flip, 90° rotation (joint on A, B, mask) |
| Metric threshold (final) | **0.75** (validation sweep) |

### Training Progress
- Smoke test validated pipeline before full 30-epoch run
- Training resumed once after Kaggle multiprocessing crash (epoch 9 checkpoint)
- Best validation IoU at epoch **29**: **0.7319**
- Some overfitting observed (train IoU ~0.80 vs val IoU ~0.73 at end)

### Stage 2 Final Results (ResNet34)

| Split | Threshold | IoU | F1 | Precision | Recall | Accuracy |
|-------|-----------|-----|-----|-----------|--------|----------|
| **Validation** | 0.75 | **0.7319** | 0.8452 | 0.8369 | 0.8538 | 0.9058 |
| **Test (2,000)** | 0.75 | **0.6985** | 0.8225 | 0.8178 | 0.8272 | 0.9100 |

Val–test gap: **3.34 IoU points**

### Stage 2 Deliverables
- `resnet34_siamese_baseline_full_best.pth`
- `resnet34_siamese_baseline_full_last.pth`
- `resnet34_siamese_baseline_full_history.csv`
- `baseline_resnet34_siamese_results.csv`
- `final_baseline_summary.csv`
- Prediction visualizations on validation and test

---

## 7. Stage 3 — ResNet50 Siamese CNN Baseline

**Objective:** Compare a deeper CNN backbone (ResNet50) against ResNet34 to justify moving beyond pure CNNs.

### Architecture
Same Siamese + difference + FPN pipeline as Stage 2, with **ResNet50** encoder and adjusted channel projections for the FPN decoder.

### Training Configuration
Same general setup as ResNet34 (30 epochs, BCE+Dice, AdamW, same augmentations and split).

### Stage 3 Final Results (ResNet50)

| Split | Threshold | IoU | F1 | Precision | Recall | Accuracy |
|-------|-----------|-----|-----|-----------|--------|----------|
| **Validation** | 0.55 | **0.7256** | 0.8410 | 0.8405 | 0.8414 | 0.9042 |
| **Test (2,000)** | 0.55 | **0.6800** | 0.8095 | 0.8242 | 0.7953 | 0.9057 |

Val–test gap: **4.56 IoU points**

### Stage 3 Conclusion
**ResNet50 did not outperform ResNet34** on this dataset. Deeper CNN alone is insufficient — motivates Stage 4 local–global design.

### Stage 3 Deliverables
- ResNet50 checkpoint files (in `mlcd_resnet50_outputs`)
- `cnn_baseline_comparison_resnet34_resnet50.csv`
- Saved in `mlcd_baseline_essential_files` zip for downstream notebooks

---

## 8. Stage 4 — Proposed Local–Global Model (CNN + SwinV2)

**Notebook:** `mlcd-stage4-local-global-cnn-swin-model (1).ipynb`  

**Objective:** Combine **local CNN features** (fine spatial detail) with **global Swin Transformer features** (long-range context).

### Architecture: LocalGlobal ResNet34 + SwinV2-T Attention Fusion FPN

```
Image A ── ResNet34 Local Encoder ──┐
                                     ├── |diff| at 4 scales ── Attention Fusion ── FPN Decoder ── Change Map
Image B ── ResNet34 Local Encoder ──┘
Image A ── SwinV2-T Global Encoder ──┐
                                     ├── |diff| at 4 scales ── (fused with local)
Image B ── SwinV2-T Global Encoder ──┘
```

| Component | Detail |
|-----------|--------|
| Local branch | ResNet34 (ImageNet pretrained) |
| Global branch | `swinv2_tiny_window8_256` via timm |
| Swin channel dims | [96, 192, 384, 768] |
| Fusion | AttentionFusionBlock at 4 scales (learned local/global weighting) |
| Decoder | FPN-style, 128 decoder channels |
| Output | 1×256×256 logits |
| Total parameters | **~50.4M** |
| GPU memory (batch 8) | ~0.7–0.9 GB allocated |

### Training Configuration

| Hyperparameter | Value |
|----------------|-------|
| Batch size | 8 (full training) |
| Optimizer | AdamW |
| Learning rate | 5e-5 |
| Weight decay | 1e-4 |
| Loss | BCE + Dice with pos-weight |
| Epochs | 30 |
| Training metric threshold | 0.45 (during training) |
| Scheduler | ReduceLROnPlateau (patience 4) |
| Augmentation | Same as baselines (flip + rotation) |

### Training Outcome
- Smoke test passed (shape-safe end-to-end before full run)
- Full 30-epoch training completed (with Kaggle draft-save issues; artifacts manually preserved)
- Best validation IoU at epoch **30**: **0.7743**
- Training IoU at epoch 30: ~0.898 (overfitting trend, but validation still improving)

### Baseline vs Proposed (Validation, from training logs)

| Model | Best Val IoU |
|-------|-------------|
| ResNet34 Siamese FPN | 0.7319 |
| ResNet50 Siamese FPN | 0.7256 |
| **Proposed Local–Global** | **0.7743** |

Improvement over ResNet34: **+4.24 val IoU points**  
Improvement over ResNet50: **+4.87 val IoU points**

### Stage 4 Deliverables (saved to `mlcd_stage4_proposed_outputs.zip`)
- `local_global_resnet34_swinv2_full_best.pth` (~578 MB)
- `local_global_resnet34_swinv2_full_last.pth`
- `local_global_resnet34_swinv2_full_history.csv`
- Downloaded notebook source

---

## 9. Stage 5 — Final Evaluation on Validation and Test

**Notebook:** `mlcd-stage5-test-evaluation.ipynb`  

**Objective:** Load saved best checkpoint, run validation threshold sweep, evaluate on **all 2,000 test images**, visualize predictions, save final results. **No retraining.**

### Evaluation Protocol
1. Restore checkpoint from `mlcd_stage4_proposed_outputs`
2. Rebuild dataset with same label policy and 85/15 train/val split
3. Full validation threshold sweep (0.05–0.95, step 0.05)
4. Select best threshold on **validation only**
5. Evaluate validation and test with global pixel-wise metrics (TP/FP/FN/TN aggregated across all batches)
6. Save CSVs and zip outputs

### Checkpoint Loaded
| Field | Value |
|-------|-------|
| File | `local_global_resnet34_swinv2_full_best.pth` |
| Size | 577.81 MB |
| Epoch | 30 |
| Stored best val IoU | 0.7743 |

### DataLoader Verification
| Split | Samples | Batches (batch=8) |
|-------|---------|-------------------|
| Train | 6,970 | 872 |
| Validation | 1,229 | 154 |
| **Test** | **2,000** | **250** |

### Validation Threshold Sweep (Top Results)

| Threshold | Val IoU | Val F1 |
|-----------|---------|--------|
| **0.65** | **0.7784** | 0.8754 |
| 0.70 | 0.7783 | 0.8753 |
| 0.60 | 0.7779 | 0.8750 |
| 0.75 | 0.7771 | 0.8746 |
| 0.45 (training default) | 0.7743 | 0.8728 |

**Selected threshold:** **0.65**

### Stage 5 Final Results — Proposed Model

| Split | Threshold | IoU | F1 | Precision | Recall | Accuracy | Loss |
|-------|-----------|-----|-----|-----------|--------|----------|------|
| **Validation** | 0.65 | **0.7784** | 0.8754 | 0.8724 | 0.8785 | 0.9247 | 0.3563 |
| **Test (2,000)** | 0.65 | **0.7422** | 0.8520 | 0.8603 | 0.8439 | 0.9262 | 0.4751 |

Val–test gap: **3.62 IoU points**

### Stage 5 Deliverables
- `proposed_local_global_results.csv`
- `proposed_local_global_summary.csv`
- `proposed_local_global_val_threshold_sweep.csv`
- `mlcd_stage5_evaluation_outputs.zip`
- Test prediction visualizations (8 samples)

---

## 10. Master Results Table

### All Models — Final Benchmark (IoU Primary)

| Model | Type | Val IoU | Test IoU | Test F1 | Test Prec. | Test Recall | Δ Test IoU vs ResNet34 |
|-------|------|---------|----------|---------|------------|-------------|-------------------------|
| Siamese ResNet34 FPN | CNN baseline | 0.7319 | **0.6985** | 0.8225 | 0.8178 | 0.8272 | — |
| Siamese ResNet50 FPN | CNN baseline | 0.7256 | 0.6800 | 0.8095 | 0.8242 | 0.7953 | −1.85 |
| **LocalGlobal ResNet34 + SwinV2-T** | **Proposed** | **0.7784** | **0.7422** | **0.8520** | **0.8603** | **0.8439** | **+4.37** |

### Generalization (Validation → Test Drop)

| Model | Val IoU | Test IoU | Drop |
|-------|---------|----------|------|
| ResNet34 | 0.7319 | 0.6985 | 3.34 |
| ResNet50 | 0.7256 | 0.6800 | 4.56 |
| **Proposed** | 0.7784 | 0.7422 | **3.62** |

The proposed model generalizes **similarly to ResNet34** ( comparable val–test gap ) while operating at a **higher performance level**.

---

## 11. Qualitative Findings (Visual Analysis)

Test-set visualizations (threshold 0.65) show:

### Strengths
- Good detection of **large, compact** changed regions (rectangular land parcels, broad zones)
- Reasonable localization on **clear diagonal/linear** changes when structures are thick enough
- Correct **no-change** predictions on many empty scenes
- Probability heatmaps show confident activation on major change areas

### Weaknesses
- **Small change regions** sometimes missed entirely
- **Holes / fragmentation** inside large changed areas (under-segmentation)
- **Thin linear changes** (e.g. narrow shoreline or road-like structures) poorly captured
- **Boundary imprecision** — predicted edges jagged vs smooth ground truth

These patterns explain why IoU is strong but still below 80% on test: IoU penalizes missed pixels and boundary errors heavily.

---

## 12. Artifacts and Deliverables

### Notebooks
| File | Stage |
|------|-------|
| `stage1-dataset-exploration-mlcd (2).ipynb` | Stage 1 |
| `__notebook_source__ (1).ipynb` / baseline notebook | Stage 2 |
| `mlcd-stage4-local-global-cnn-swin-model (1).ipynb` | Stage 4 |
| `mlcd-stage5-test-evaluation.ipynb` | Stage 5 |

### Data / Report CSVs and JSON
| File | Description |
|------|-------------|
| `mlcd_dataset_summary (1).json` | Global dataset statistics |
| `mlcd_valid_samples (1).csv` | All valid A/B/label pairs |
| `mlcd_split_summary (1).csv` | Per-split dimension and change stats |
| `mlcd_skipped_incomplete_samples (1).csv` | Incomplete pair log |
| `mlcd_raw_label_values (1).csv` | Label value 0/128/255 analysis |
| `resnet34_siamese_baseline_full_history.csv` | Per-epoch ResNet34 training log |
| `final_baseline_summary.csv` | ResNet34 val/test summary |
| `baseline_resnet34_siamese_results.csv` | Detailed ResNet34 results |
| `proposed_local_global_summary.csv` | Stage 5 final val/test summary |
| `proposed_local_global_results.csv` | Stage 5 detailed results |
| `proposed_local_global_val_threshold_sweep.csv` | Stage 5 threshold sweep |

### Model Checkpoints (Kaggle output zips)
| Archive | Contents |
|---------|----------|
| `mlcd_baseline_essential_files` | ResNet34 baseline checkpoints, CSVs |
| `mlcd_resnet50_outputs` | ResNet50 checkpoints, comparison CSV |
| `mlcd_stage4_proposed_outputs` | Proposed model best/last + history |
| `mlcd_stage5_evaluation_outputs.zip` | Final evaluation CSVs |

### Reference Documents
| File | Description |
|------|-------------|
| `STAGE5_KAGGLE_COMPLETE_CELLS.md` | Copy-paste cell reference for Stage 5 |
| `MLCD_PROJECT_PHASE0_TO_PHASE5_REPORT.md` | This report |

---

## 13. Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Binary mask via `label > 0` | Preserves 128 and 255 as change; avoids discarding ~2.5% ambiguous pixels |
| 85/15 train/val from train split | Keeps official 2,000 test set untouched for final evaluation |
| Global metrics (not batch-averaged IoU) | Correct IoU computation across full validation/test sets |
| Validation-only threshold sweep | Prevents test set leakage |
| Shared Siamese encoder (baselines) | Standard change detection design; fair comparison |
| ResNet34 local + SwinV2-T global | Balances local detail and global context within T4 VRAM |
| Attention fusion (not simple concat) | Learns scale-wise local vs global weighting |
| BCE + Dice loss | Handles class imbalance; stable for segmentation |
| `num_workers=0` | Avoids Kaggle multiprocessing / CUDA instability |
| AMP mixed precision | Faster training, lower VRAM on T4/P100 |

---

## 14. Challenges Encountered and Resolutions

| Challenge | Resolution |
|-----------|------------|
| Label value 128 ambiguity | Visual inspection; kept `label > 0` policy |
| Zero val IoU during smoke test | Threshold too high early in training; added threshold sweep |
| Kaggle crash at epoch 10 (ResNet34) | Resumed from checkpoint with `num_workers=0` |
| ResNet50 underperformed ResNet34 | Documented; motivated transformer-based global branch |
| Kaggle draft save / ConcurrencyViolation | Manually downloaded checkpoints, notebook source, and zips |
| Stage 5 cell referenced `proposed_model` | Removed training memory-probe code from eval notebook |
| Missing `FileLink` import | Added to imports in Stage 5 notebook |
| Val 77.4% vs test 74.2% expectation gap | Normal generalization gap; test number is the official benchmark |

---

## 15. Summary

Stages 0–5 are complete as documented in this report:

- Phase 0 — project setup and dataset access  
- Stage 1 — dataset exploration and label policy  
- Stage 2 — ResNet34 Siamese baseline (test IoU 0.6985)  
- Stage 3 — ResNet50 Siamese baseline (test IoU 0.6800)  
- Stage 4 — proposed CNN + SwinV2 model (30-epoch training)  
- Stage 5 — validation sweep and **2,000-image test evaluation** (test IoU **0.7422**)

Extended ablation (Phase 7), interpretability (Phase 8), and publication figures (Phase 9) are provided in the companion notebooks and CSVs in this repository.

---

## Appendix A — Official Test Set Result (Copy-Paste Ready)

```
Model:    LocalGlobal ResNet34 + SwinV2-T Attention Fusion FPN
Split:    Test (n=2000)
Threshold: 0.65
IoU:       0.7422
F1:        0.8520
Precision: 0.8603
Recall:    0.8439
Accuracy:  0.9262
Loss:      0.4751
```

---

## Appendix B — Baseline Test Results (Copy-Paste Ready)

```
ResNet34 Siamese FPN | Test | threshold 0.75 | IoU 0.6985 | F1 0.8225
ResNet50 Siamese FPN | Test | threshold 0.55 | IoU 0.6800 | F1 0.8095
```

---

*End of Report — MLCD Project Phase 0 through Stage 5*
