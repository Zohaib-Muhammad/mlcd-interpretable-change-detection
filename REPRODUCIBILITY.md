# Reproducibility Guide

Experiments use **Kaggle Notebooks** (Tesla T4 or P100), **Python 3.12**, **PyTorch**, **timm**, seed **42**, and `num_workers=0`.

---

## Phase map

| Phase | Notebook | Guide | Train? |
|-------|----------|-------|--------|
| 1 | `stage1-dataset-exploration-mlcd.ipynb` | Report §Stage 1 | No |
| 4 | `mlcd-stage4-local-global-cnn-swin-model.ipynb` | [`docs/MLCD_PROJECT_PHASE0_TO_PHASE5_REPORT.md`](docs/MLCD_PROJECT_PHASE0_TO_PHASE5_REPORT.md) | Yes |
| 5 | `mlcd-stage5-test-evaluation.ipynb` | [`docs/STAGE5_KAGGLE_COMPLETE_CELLS.md`](docs/STAGE5_KAGGLE_COMPLETE_CELLS.md) | No |
| 7 | `mlcd-stage7-ablation-*.ipynb` (3 notebooks) | [`docs/STAGE7_PHASE7_KAGGLE_COMPLETE_CELLS.md`](docs/STAGE7_PHASE7_KAGGLE_COMPLETE_CELLS.md) | Partial |
| 8 | `mlcd-stage8-interpretability-analysis.ipynb` | [`docs/STAGE8_PHASE8_KAGGLE_INSTRUCTIONS.md`](docs/STAGE8_PHASE8_KAGGLE_INSTRUCTIONS.md) | No |
| 9 | `mlcd-phase9-publication-figures.ipynb` | [`docs/STAGE9_PUBLICATION_FIGURES_KAGGLE.md`](docs/STAGE9_PUBLICATION_FIGURES_KAGGLE.md) | No |

---

## Phase 7 ablation (four variants)

| Variant | Notebook | Test IoU |
|---------|----------|----------|
| `local_only` | `mlcd-stage7-ablation-local-only.ipynb` | 0.6842 |
| `global_only` / `full_attention` | `mlcd-stage7-ablation-global-and-full.ipynb` | 0.7278 / **0.7422** |
| `concat_fusion` | `mlcd-stage7-ablation-concat-fusion.ipynb` | 0.7394 |

Summary: [`results/tables/phase7_ablation_summary.csv`](results/tables/phase7_ablation_summary.csv)

---

## Phase 8 stratified IoU (changed pixels)

| Geometry | Mean test IoU |
|----------|---------------|
| Large | 0.745 |
| Medium | 0.508 |
| Small | 0.288 |
| Linear | 0.307 |

---

## Environment

| Setting | Value |
|---------|-------|
| Platform | Kaggle Notebooks |
| GPU | Tesla T4 |
| AMP | On when CUDA is available |
| Libraries | PyTorch, torchvision, timm, OpenCV, pandas, matplotlib |

Attach datasets from [`DATASETS.md`](DATASETS.md) before running.
