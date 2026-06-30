# External Datasets & Checkpoints

Raw imagery and model weights are **not** stored in this repository. Use the sources below on Kaggle.

---

## MLCD imagery (required)

| Source | URL | Notes |
|--------|-----|-------|
| **EFI-SAM (canonical)** | [github.com/juncyan/efi-sam](https://github.com/juncyan/efi-sam) | Original MLCD release — cite Huang et al. |
| **Kaggle mirror** | [Macao Land Change Detection](https://www.kaggle.com/datasets/zohaibmcheema/macao-land-change-detection-mlcd-dataset) | Reformatted triplets for Kaggle (author: Zohaib Muhammad) |

### Partition used in the paper

| Split | Images |
|-------|--------|
| Train | 8,199 (one incomplete triplet excluded) |
| Test | 2,000 |
| Train/val | 85 / 15 from train only; seed 42 |

**Label policy:** `label > 0` → change.

---

## Kaggle checkpoint datasets

| Slug | Used in |
|------|---------|
| `mlcd_baseline_essential_files` | ResNet34 baseline (Stages 2–3) |
| `mlcd_resnet50_outputs` | ResNet50 baseline |
| **`mlcd_stage4_proposed_outputs`** | **Stages 5, 7–9** (proposed model checkpoint) |
| `mlcd_stage5_evaluation_outputs` | Stage 5 CSV exports |
| `mlcd_stage7_ablation_outputs` | Phase 7 per-variant outputs |
| `mlcd_stage8_interpretability_outputs` | Phase 8 stratified / XAI exports |

Add public Kaggle URLs here when datasets are published.

---

## In this repository

| Path | Content |
|------|---------|
| [`dataset/`](dataset/) | Sample lists and split metadata |
| [`results/tables/`](results/tables/) | Paper result CSVs |
| [`results/figures/`](results/figures/) | Paper Figs 1–6 |
