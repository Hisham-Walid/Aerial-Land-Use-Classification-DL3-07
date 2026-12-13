# Contributions and discussion record — DL3-07

**Status:** This is an assignment-based responsibility plan. The project implementation was initially assembled with AI assistance; the named students should test, review, correct, and document their actual contributions. Do **not** claim commits or experiments that did not occur.

| Student | Assigned role | Files to inspect / own | Discussion preparation |
| --- | --- | --- | --- |
| Hisham Walid | Role A — Data and CNN | `src/data_preparation.py`, `src/scratch_model.py`, `src/math_reference.py`, `data/split_manifest.csv` | Sampling, leakage, 60/20/20, 25,829 parameter calculation, 3×3 with dilation=2 has effective span 5×5 |
| Yara Elkhwisky | Role B — Transfer learning | `src/transfer_model.py`, checkpoints `B0.keras` and `B1.keras`, `results/fine_tuning_weight_change.json` | ImageNet backbone vs head, frozen BatchNorm, last 20 layers, best B0 initialization, verify ΔW > tolerance |
| Yamen Mohamed | Role C — Evaluation | `src/evaluation.py`, `src/gradcam.py`, `src/report_generator.py`, `results/results.csv`, figures | Accuracy vs macro-F1, 5×5 matrix, blur / grayscale robustness, paired Grad-CAM, CPU latency and trade-offs |

## Evidence log (fill with real work only)

| Date | Contributor | Real action taken | Evidence path / GitHub commit |
| --- | --- | --- | --- |
| Not yet recorded | — | Review, execution and analysis pending | — |

## Individual discussion checklist

Each member should be able to explain a model/math item for ~2 minutes, make a small live code modification for ~2 minutes, and point to contribution evidence for ~1 minute.

- Hisham: Calculate convolution weights `(3×3×16+1)×32=4,640`, show 48×48 output maintained by SAME with dilation rate 2, adjust the dilation factor and explain effective span.
- Yara: Explain ImageNet weights, why train head before backbone, show `last20` trainable exceptions, show `delta W` and explain why BN is frozen.
- Yamen: Calculate precision/recall/F1 from one real confusion matrix row/column, show how blur shifts predictions, and regenerate one Grad-CAM example.

**Shared:** everyone should read the other model family's code, the actual validation curves, and the measured comparison table before the defense.
