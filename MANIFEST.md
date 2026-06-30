# Repository contents

Official code release for the IEEE Access paper on interpretable local–global change detection on MLCD.

**Authors:** Zohaib Muhammad (first), Muhammad Kashif Hanif (corresponding)  
**Affiliation:** Government College University Faisalabad

---

## Root files

| File | Purpose |
|------|---------|
| `README.md` | Overview, headline results, quick start |
| `LICENSE` | MIT |
| `CITATION.cff` | Citation metadata |
| `DATASETS.md` | External data and checkpoint links |
| `REPRODUCIBILITY.md` | Phase-by-phase Kaggle workflow |
| `MANIFEST.md` | This inventory |

---

## Notebooks (8)

| Notebook | Phase | Description |
|----------|-------|-------------|
| `stage1-dataset-exploration-mlcd.ipynb` | 1 | Dataset validation and split statistics |
| `mlcd-stage4-local-global-cnn-swin-model.ipynb` | 4 | Train proposed LocalGlobal ResNet34 + SwinV2-T |
| `mlcd-stage5-test-evaluation.ipynb` | 5 | Official test evaluation (IoU **0.7422**) |
| `mlcd-stage7-ablation-local-only.ipynb` | 7 | Ablation: `local_only` variant |
| `mlcd-stage7-ablation-global-and-full.ipynb` | 7 | Ablation: `global_only` and `full_attention` |
| `mlcd-stage7-ablation-concat-fusion.ipynb` | 7 | Ablation: `concat_fusion` + summary aggregation |
| `mlcd-stage8-interpretability-analysis.ipynb` | 8 | Stratified IoU and dual-branch XAI |
| `mlcd-phase9-publication-figures.ipynb` | 9 | Generate paper Figs 1–6 |

Each notebook is a **completed Kaggle run** with outputs embedded or exported to `results/`.

---

## Results

### Tables (`results/tables/`)

Canonical CSVs for paper tables and figure generation.

### Figures (`results/figures/`)

`fig1_architecture_diagram.png` through `fig6_qualitative_predictions.png` plus `FIGURES_INDEX.md`.

### Dataset metadata (`dataset/`)

Sample lists and split statistics only — **no imagery** (see `DATASETS.md`).

---

## Documentation (`docs/`)

| File | Covers |
|------|--------|
| `MLCD_PROJECT_PHASE0_TO_PHASE5_REPORT.md` | Technical report Stages 0–5 |
| `STAGE5_KAGGLE_COMPLETE_CELLS.md` | Stage 5 Kaggle reference |
| `STAGE7_PHASE7_KAGGLE_COMPLETE_CELLS.md` | Phase 7 ablation guide |
| `STAGE8_PHASE8_KAGGLE_INSTRUCTIONS.md` | Phase 8 interpretability guide |
| `STAGE9_PUBLICATION_FIGURES_KAGGLE.md` | Phase 9 figure generation guide |

---

## Not included (hosted externally)

- MLCD image triplets (EFI-SAM / Kaggle)
- Model checkpoints (Kaggle datasets)
- Phase 6 performance-closure experiments (not part of the published claims)
