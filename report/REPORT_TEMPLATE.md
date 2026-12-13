# Technical report checklist — DL3-07 (4–6 pages after formatting)

**Do not submit this checklist as if it were measured results.** After training run `python run_experiment.py --stage report` to generate `technical_report_draft.md`, then complete the indicated interpretations and export a polished 4–6-page report.

## Page 1 — Abstract and data

- Team DL3-07; Hisham Walid, Yara Elkhwisky, Yamen Mohamed.
- UC Merced labels 5–9, class names from `class_names.json`, seed 2043.
- Describe 60/20/20 per class, RGB resize 96×96, integrity hashes, near-duplicate manual review, augmentation and scaling.

## Page 2 — Models and mathematics

- Explain scratch A/A-D architecture, per-layer output shapes, 25,829 params and dilation's effective receptive field `K_eff = 5` vs `3`.
- Describe B0 and B1, ImageNet, backbone/head, frozen BatchNorm, actual changed convolution-weight norm.

## Page 3 — Actual results and learning curves

- Populate a 4-row table for A, A-D, B0, B1 with best validation epoch/loss, total/trainable params, runtime, clean accuracy/macro-F1 and CPU mean latency.
- Show representative train/validation plots and explain potential overfitting with measured epochs.

## Page 4 — Robustness, confusions, Grad-CAM

- Blur and grayscale clean-to-corrupted drops in percentage points; compare macro-F1 and accuracy.
- Name at least two **actual** class confusions, based on generated `predictions_*.csv` and confusion matrices.
- Contrast paired Grad-CAMs for 2 correct + 2 incorrect cases when present; document shortages otherwise.

## Page 5 — Interpretation, conclusion, reproducibility

- A vs A-D isolates dilation; B0 vs B1 isolates fine-tuning; A vs B1 differs in model family too.
- Pick a model using **measured** accuracy/latency, clearly discuss limitations.
- Cite dataset, original work, libraries and AI assistance; give full runnable procedure and individual contributions.

## Final mandatory checks

- [ ] 4–6 pages after rendering, all tables readable.
- [ ] No invented scores, false claims, or test-set tuning.
- [ ] Cite source and dataset license terms (check official TFDS catalog).
- [ ] Include contributor log documenting actual student work, not assigned work alone.
