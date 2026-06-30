# MLCD Phase 8 — Interpretability & Stratified Analysis

**Status: Complete (June 2026)** — stratified test IoU, 66 curated cases, 60 XAI panels.

**Notebook:** [`mlcd-stage8-interpretability-analysis.ipynb`](../notebooks/mlcd-stage8-interpretability-analysis.ipynb)

Single Kaggle notebook covering stratified test IoU, case curation, dual-branch XAI, and paper figures (Figs. 3–4).

---

## Canonical results (June 2026)

| Change geometry | n | Mean IoU |
|-----------------|---|----------|
| Large | 846 | 0.745 |
| Medium | 233 | 0.508 |
| Small | 192 | 0.288 |
| Linear | 115 | 0.307 |

| Output | Path |
|--------|------|
| Stratified summary | [`results/tables/phase8_stratified_iou_summary.csv`](../results/tables/phase8_stratified_iou_summary.csv) |
| Per-sample metrics | [`results/tables/phase8_per_sample_test_metrics.csv`](../results/tables/phase8_per_sample_test_metrics.csv) |
| Branch attribution | [`results/tables/phase8_branch_attribution_synthesis.csv`](../results/tables/phase8_branch_attribution_synthesis.csv) |
| Fig. 3 | [`results/figures/fig3_stratified_iou_bar_chart.png`](../results/figures/fig3_stratified_iou_bar_chart.png) |
| Fig. 4 | [`results/figures/fig4_xai_triptych.png`](../results/figures/fig4_xai_triptych.png) |

---

## Before you start

1. Upload or open [`mlcd-stage8-interpretability-analysis.ipynb`](../notebooks/mlcd-stage8-interpretability-analysis.ipynb) on Kaggle.
2. Set **Settings → Accelerator → GPU T4 x2** (T4 also works).
3. Turn **Internet ON** (Swin ImageNet weights on first run).
4. Attach these datasets:

| Priority | Dataset slug | Purpose |
|----------|--------------|---------|
| **Required** | `macao-land-change-detection-mlcd-dataset` | Test images (n=2000) |
| **Required** | `mlcd_stage4_proposed_outputs` | Best checkpoint (`local_global_resnet34_swinv2_full_best.pth`) |
| Recommended | `mlcd_baseline_essential_files` | CSVs / helper artifacts |
| Optional | `mlcd_stage7_ablation_outputs` | Not required for Phase 8 (Stage 4 checkpoint is used) |

5. Run cells **in order** top to bottom (17 code sections).

---

## What the notebook does (4 sub-phases in one run)

| Step | Cells | Description |
|------|-------|-------------|
| **Setup** | 1–11 | Install, data loaders, model, load Stage 4 checkpoint @ threshold **0.65** |
| **8A — Stratified eval** | 12 | Per-sample IoU on all 2000 test images; geometry bins (large / medium / small / linear); **Fig 3** bar chart |
| **8B — Curation** | 13 | Select ~50–100 cases balanced across success / partial / failure and geometry types |
| **8C — XAI** | 14–15 | Dual-branch panels: local Grad-CAM, global diff saliency, fusion local/global weights |
| **8D — Synthesis** | 16–17 | **Fig 4** triptych (success / partial / failure) + branch attribution CSV + output zip |

---

## Expected runtime

| Step | GPU time |
|------|----------|
| Setup + checkpoint load | ~10–15 min |
| 8A — full test inference (2000 images) | ~20–30 min |
| 8B — curation | < 1 min |
| 8C — XAI (~60 panels) | ~25–45 min |
| 8D — figures + zip | ~2 min |

**Total:** ~45–90 min in **one GPU session**.

---

## Configuration toggles (Cell 3)

```python
RUN_STRATIFIED_TEST_EVAL = True   # 8A
RUN_CASE_CURATION = True          # 8B
RUN_XAI_GENERATION = True         # 8C
RUN_PACKAGE_OUTPUTS = True        # zip at end

PREDICTION_THRESHOLD = 0.65       # Stage 5 official threshold — do not tune on test
TARGET_CASES_PER_TIER = 12        # success / partial / failure
MAX_XAI_PANELS = 60               # increase to 100 if session time allows
```

Set any `RUN_*` flag to `False` to skip and reload saved CSVs from `/kaggle/working/` on a re-run.

---

## Outputs

All files land in `/kaggle/working/mlcd_stage8_interpretability/` and are bundled into `mlcd_stage8_interpretability_outputs.zip`.

| File | Paper use |
|------|------------|
| `phase8_per_sample_test_metrics.csv` | Full error mining table |
| `phase8_stratified_iou_summary.csv` | Stratified results table |
| `phase8_stratified_iou_bar_chart.png` | **Fig. 3** |
| `phase8_curated_cases.csv` | Curated case list |
| `phase8_xai/*.png` | Per-case dual-branch panels |
| `phase8_xai_fig4_triptych.png` | **Fig. 4** |
| `phase8_xai_summary.csv` | Per-case fusion weights |
| `phase8_branch_attribution_synthesis.csv` | Answers “when local vs global dominates?” |

---

## Change geometry rules (Cell 10)

Geometry is computed from **ground-truth** masks (not predictions):

| Label | Rule (simplified) |
|-------|-------------------|
| **linear** | Elongated largest component (aspect ≥ 3.5, low solidity or small area fraction) |
| **large** | change ratio ≥ 20% or largest blob ≥ 15% of image |
| **medium** | change ratio 6–20% |
| **small** | change ratio < 6% (non-linear) |
| **no_change** | no changed pixels — excluded from stratified IoU means |

Error tiers (changed samples only):

| Tier | IoU |
|------|-----|
| success | ≥ 0.70 |
| partial | 0.30 – 0.70 |
| failure | < 0.30 |

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| Checkpoint not found | Attach `mlcd_stage4_proposed_outputs`; re-run Cell 4 |
| OOM during XAI | Lower `MAX_XAI_PANELS` to 30; re-run from Cell 15 |
| Grad-CAM slow | Normal — each panel runs one backward pass; reduce `MAX_XAI_PANELS` |
| Swin download fails | Enable Internet; re-run Cell 8–11 |
| Re-run figures only | Set `RUN_STRATIFIED_TEST_EVAL=False`, keep CSVs in working dir, run Cells 16–17 |
