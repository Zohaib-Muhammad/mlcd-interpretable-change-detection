# Stage 9: Publication Figures on Kaggle

All six IEEE Access figures were generated on Kaggle (June 2026).

| Item | Location |
|------|----------|
| Notebook | [`notebooks/mlcd-phase9-publication-figures.ipynb`](../notebooks/mlcd-phase9-publication-figures.ipynb) |
| Output figures | [`results/figures/`](../results/figures/) |

---

## Kaggle setup

| Setting | Value |
|---------|-------|
| Accelerator | **GPU T4** (or T4×2) |
| Internet | **ON** |

## Datasets to attach

- `macao-land-change-detection-mlcd-dataset`
- `mlcd_stage4_proposed_outputs`

---

## Outputs

| File | Paper |
|------|-------|
| `fig1_architecture_diagram.png` | Fig. 1 |
| `fig2_ablation_bar_chart.png` | Fig. 2 |
| `fig3_stratified_iou_bar_chart.png` | Fig. 3 |
| `fig4_xai_triptych.png` | Fig. 4 |
| `fig5_efficiency_comparison.png` | Fig. 5 |
| `fig6_qualitative_predictions.png` | Fig. 6 |

Fig. 4 / Fig. 6 cases: `01719` (success), `01497` (partial), `00356` (failure) at threshold **0.65**. XAI colormap: **magma**.

---

## Re-run

1. Upload the notebook to Kaggle.
2. Attach the datasets above; enable GPU and Internet.
3. Run all cells and download the output zip.
4. Copy PNGs into `results/figures/`.
