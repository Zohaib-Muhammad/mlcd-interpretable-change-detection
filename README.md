# MLCD Interpretable Local–Global Change Detection

Official code release for the IEEE Access paper:

> **Interpretable Local–Global Feature Fusion for Coastal Land Change Detection on MLCD: Ablation Evidence and Geometry-Aware Error Analysis**  
> **Zohaib Muhammad** and **Muhammad Kashif Hanif**  
> Government College University Faisalabad

Pixel-wise land-cover change detection on the **MLCD (Macao Land Change Detection)** dataset using a **LocalGlobal ResNet34 + SwinV2-T Attention Fusion FPN**, with ablation analysis and geometry-aware interpretability.

---

## Headline result

| Model | Test IoU | Test F1 | Threshold | vs ResNet34 |
|-------|----------|---------|-----------|-------------|
| Siamese ResNet34 FPN (baseline) | 0.6985 | 0.8225 | 0.75 | — |
| **LocalGlobal ResNet34 + SwinV2-T (proposed)** | **0.7422** | **0.8520** | **0.65** | **+4.37 IoU** |

Evaluation on 2,000 official MLCD test images; threshold selected on validation only.

---

## Repository layout

```
├── README.md
├── MANIFEST.md              # Full file inventory
├── DATASETS.md              # External data & checkpoints
├── REPRODUCIBILITY.md       # Kaggle workflow by phase
├── notebooks/               # Completed experiment notebooks
├── results/tables/          # Paper tables (CSV)
├── results/figures/         # Paper figures (PNG)
├── dataset/                 # Metadata only (no images)
└── docs/                    # Kaggle reproduction guides
```

---

## Quick start (Kaggle)

Experiments use **Kaggle Notebooks** (Tesla T4), **PyTorch**, and **timm**.

1. Attach datasets from [`DATASETS.md`](DATASETS.md) (MLCD imagery + `mlcd_stage4_proposed_outputs`).
2. **Training** — [`notebooks/mlcd-stage4-local-global-cnn-swin-model.ipynb`](notebooks/mlcd-stage4-local-global-cnn-swin-model.ipynb)
3. **Test evaluation** — [`notebooks/mlcd-stage5-test-evaluation.ipynb`](notebooks/mlcd-stage5-test-evaluation.ipynb)
4. **Ablation** — [`notebooks/mlcd-stage7-ablation-local-only.ipynb`](notebooks/mlcd-stage7-ablation-local-only.ipynb) and companion Stage 7 notebooks
5. **Interpretability** — [`notebooks/mlcd-stage8-interpretability-analysis.ipynb`](notebooks/mlcd-stage8-interpretability-analysis.ipynb)
6. **Figures** — [`notebooks/mlcd-phase9-publication-figures.ipynb`](notebooks/mlcd-phase9-publication-figures.ipynb)

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for details.

---

## Data

- **Canonical MLCD:** [github.com/juncyan/efi-sam](https://github.com/juncyan/efi-sam) (Huang et al.)
- **Kaggle mirror:** [Macao Land Change Detection](https://www.kaggle.com/datasets/zohaibmcheema/macao-land-change-detection-mlcd-dataset) (reformatted for notebook workflows)

---

## Citation

```bibtex
@article{muhammad2026mlcd,
  title   = {Interpretable Local--Global Feature Fusion for Coastal Land Change Detection on {MLCD}: Ablation Evidence and Geometry-Aware Error Analysis},
  author  = {Muhammad, Zohaib and Hanif, Muhammad Kashif},
  journal = {IEEE Access},
  year    = {2026},
  note    = {Government College University Faisalabad; DOI to be added}
}
```

See also [`CITATION.cff`](CITATION.cff).

---

## License

MIT — see [`LICENSE`](LICENSE). Checkpoints and dataset terms may apply separately.

---

## Contact

**Corresponding author:** Muhammad Kashif Hanif, Government College University Faisalabad
