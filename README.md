# Aerial Land-Use Recognition II — Team DL3-07

**Deep Learning Final Project | AASTMT — College of Artificial Intelligence | Fall 2026–2027**

A controlled five-class comparison of scratch convolutional networks, a dilated-CNN ablation, and frozen versus fine-tuned ImageNet MobileNetV2. The study uses **UC Merced Land Use** images, original **label IDs 5, 6, 7, 8, 9** and assignment **seed 2043**. It reports real held-out results and explanations—never invented scores.

> **Current status:** All four models were trained and evaluated successfully on GitHub Actions (Linux CPU, Python 3.11). Measured results and figures are committed. VS Code is the local development option; Google Colab was not used for the reported experiment.

## Team

| Member | Official role | Main project responsibility |
| --- | --- | --- |
| **Hisham Walid** | A — Data & CNN | Locked data manifest, preprocessing, custom CNN A and A-D, layer and parameter calculations |
| **Yara Elkhwisky** | B — Transfer learning | Frozen MobileNetV2 B0, fine-tuning B1, frozen/unfrozen parameter and convolution-weight checks |
| **Yamen Mohamed** | C — Evaluation | Four-model metrics and comparisons, robustness, confusion matrices, Grad-CAM, errors, technical report |

**Collaboration:** team members can be added as GitHub collaborators later; `CONTRIBUTIONS.md` is a responsibility plan, not a claim that each person already made code commits.

## Official requirements at a glance

| Item | Exact setting |
| --- | --- |
| Dataset | `uc_merced` (TFDS, `train` split), only original class IDs `5–9` |
| Label encoding | preserve ordered ID sequence, remap to `0–4`; class names derived from TFDS `int2str` |
| Image split | **60 train + 20 val + 20 test per class** = 300 / 100 / 100 |
| Sampling | one fixed seed **2043**, sample without replacement, never change between experiments |
| Preprocessing | resize to `96×96×3`, RGB float32; flips and rotations ±10° in train only |
| Normalization | scratch models `x/255`, MobileNet `x/127.5−1` (equivalent to `mobilenet_v2.preprocess_input`) |
| Model A | Conv 16 → pool → Conv 32 → pool → Conv 64 → pool → GAP → Dense 32 → dropout .2 → Dense 5 |
| Model A-D | A with `dilation_rate=2` only in Conv 32 |
| Model B0 | ImageNet MobileNetV2 frozen, train custom classification head |
| Model B1 | best B0 checkpoint, last 20 backbone layers trainable except all BatchNorm layers |
| Epochs | A: 12; A-D: 12; B0: 8; B1: 4 additional (**36 total**) |
| Optimizer/loss/batch | Adam, sparse categorical cross-entropy, batch 16 |
| LR | A/A-D/B0 `1e-3`, B1 `1e-5` |
| Selection | best **validation loss** checkpoint, test never used for hyperparameter decisions |
| Robustness | same test images with 3×3 Gaussian blur σ=.8, separately grayscale-to-RGB |
| Explainability | A and B1 Grad-CAM, ideally paired two correct + two incorrect examples |
| Runtime | mean CPU single-image prediction time, ≥100 trials after warm-up |

## Results and execution

| Model | Clean accuracy | Macro F1 | Blur accuracy | Grayscale accuracy |
| --- | ---: | ---: | ---: | ---: |
| A | 74% | 72.49% | 71% | 57% |
| A-D | 65% | 64.58% | 60% | 58% |
| B0 | 99% | 99.00% | 98% | 93% |
| B1 | 99% | 99.00% | 99% | 95% |

See [final report](report/FINAL_REPORT.md), [full results](results/full_results.json), and [successful workflow run](../../actions/runs/49163198480). B1 offers the best measured robustness; A has lower CPU latency.

### Reproduce using GitHub Actions (verified)

Open Actions → Train and evaluate DL3-07 → Run workflow. The workflow downloads a checksum-verified UC Merced mirror, trains and evaluates the models, and uploads an artifact containing checkpoints. It also commits measured outputs to the repository. Download the existing run artifact if you only need the trained weights; no retraining is necessary while it remains available.

### Local development in VS Code (Windows)

Open the repository folder in VS Code, select Python 3.11, and open a Command Prompt terminal:

```bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python run_experiment.py --stage all
```

Local execution has not been verified on the team's Windows laptop. The default dataset server previously timed out in CI; if it fails locally, use the verified GitHub Actions workflow instead. CPU execution does not require CUDA. The first run also downloads ImageNet weights.

### Alternatively run one stage at a time

```bash
python run_experiment.py --stage data      # Role A: fixed split, hashes and QA
python run_experiment.py --stage scratch   # Role A: train A and A-D
python run_experiment.py --stage transfer  # Role B: train B0 then B1
python run_experiment.py --stage evaluate  # Role C: test metrics, plots, Grad-CAM
python run_experiment.py --stage report    # Role C: evidence-based report draft
```

Notebook equivalents are in `notebooks/` and execute the same official Python modules, so results do not silently differ between notebooks and scripts. Work from the **repository root** when running commands.

### Important: fixed manifest + integrity

`data/split_manifest.csv` is generated once on the first data run. It contains source TFDS enumeration indices, old/new labels, class names, image dimensions, SHA-256 checksums and split assignments. Subsequent data runs reuse the same manifest and **verify that the original dataset image bytes have not changed**. The split is always class-balanced. If the source version/order changes, the loader raises an error instead of silently changing the test set.

The loader removes duplicate source hashes before sampling and flags cross-split perceptual-hash candidates for manual review in `data/near_duplicate_candidates.csv`, with `data/near_duplicate_contact_sheet_*.png` for visual inspection. Four flagged freeway pairs were visually reviewed; no identical pair was apparent, but geographic overlap cannot be ruled out. See the final report. If duplicates reduce a class below the required quota, seek instructor approval; do not secretly change the sampling scheme. Source-image payload, resized-image payload, source citation and dataset sizes are recorded in `data/dataset_summary.json`.

**Do not run `--force-data` after any training.** That option is for starting a fresh experiment from zero; if used, all checkpoints and metrics must be regenerated.

## Reproducible results and generated files

```text
Aerial-Land-Use-Classification-DL3-07/
├── README.md                      # documentation and run instructions
├── CONTRIBUTIONS.md               # roles and contribution checklist
├── requirements.txt
├── run_experiment.py              # command-line orchestration
├── notebooks/
│   ├── 01_Data_Preparation.ipynb
│   ├── 02_Custom_CNN.ipynb
│   ├── 03_Transfer_Learning.ipynb
│   └── 04_Evaluation_and_Report.ipynb
├── src/
│   ├── config.py
│   ├── data_preparation.py
│   ├── math_reference.py
│   ├── reproducibility.py
│   ├── scratch_model.py
│   ├── transfer_model.py
│   ├── evaluation.py
│   ├── gradcam.py
│   └── report_generator.py
├── tests/test_math_reference.py
├── .github/workflows/train.yml    # verified automated training
├── data/
│   ├── split_manifest.csv         # generated, commit to reproduce chosen images
│   ├── dataset_summary.json       # generated metadata + citation
│   ├── class_names.json           # generated using official TFDS label mapping
│   ├── near_duplicate_candidates.csv # generated manual-review candidates
│   ├── train.npz                  # generated, ignored due size
│   ├── val.npz                    # generated, ignored due size
│   └── test.npz                   # generated, ignored due size
├── checkpoints/                   # .keras weights, gitignored (retrain instead)
├── results/                       # histories, parameter/math tables, predictions, metrics
├── figures/                       # learning curves, 5x5 matrices, Grad-CAM overlays
└── report/
    ├── REPORT_TEMPLATE.md         # required analysis checklist
    ├── technical_report_draft.md  # generated from measured metrics
    └── FINAL_REPORT.md            # reviewed report
```

**GitHub submission:** the successful workflow committed `data/split_manifest.csv`, `data/dataset_summary.json`, generated `results/*.csv`, `results/*.json`, and `figures/*.png` after training. `.keras` checkpoints and `.npz` preprocessed input are large and excluded by default; include the reproducible procedure given above or provide checkpoint links separately if your instructor requests them. Do not publish the 500 original dataset images.

## What the four models test

**A vs A-D** isolates the **dilation change** while keeping a fixed model structure, seed, number of weights and 12-epoch budget. A 3×3 filter with dilation 2 sees a 5×5 effective span without adding parameters: `K_eff = d(K−1)+1 = 5`. Each model should have **25,829** parameters. A wider context may help or hurt: judge from actual measurements.

**B0 vs B1** asks whether updating late pretrained **convolution weights** helps. B0 changes only the classification head; B1 resumes from the **best B0 validation checkpoint**, unfreezes exactly the last 20 MobileNetV2 layers excluding BatchNorm, recompiles with the lower rate, and logs an actual convolution-kernel weight difference in `results/fine_tuning_weight_change.json`. A changed head alone is not genuine fine-tuning.

**A vs B1** contrasts two model families with different architecture, size, ImageNet initialization and training procedures. Do **not** attribute their entire performance difference to pretraining.

## Evaluation methodology

Accuracy and macro-F1 (mean of the 5 per-class F1 scores) are reported on **exactly 100 same held-out examples**, for clean, blurred and grayscale views. There are separate 5×5 confusion matrices and per-class precision, recall, F1. Robustness drops are calculated in **percentage points**, not relative percent. The evaluation script never modifies weights or retrains.

For mean CPU latency, inference is performed with `tf.device('/CPU:0')`, single images, 10 warmup passes, then 100 synchronous passes per model on the same machine. Timings are **machine-specific**. Compare those results with accuracy and robustness rather than blindly choosing the highest clean accuracy.

Grad-CAM overlays are generated for A and B1 using last spatial convolutional maps; labels, predictions and confidence are annotated. The selection first seeks two jointly correct plus two jointly incorrect test cases, falling back to labeled additional examples if there are too few. This shortage is recorded explicitly.

## Reproducibility and verification

Run quick math/syntax checks without installing TensorFlow:

```bash
python -m unittest discover -s tests -v
python -m compileall -q src run_experiment.py
```

Run those before training. Run `python run_experiment.py --stage all` for scientific results. The code logs platform, Python/TensorFlow/NumPy/TFDS/scikit-learn versions, seed, GPU visibility, saved best-epoch information, wall-clock training times, and the trainable vs non-trainable counts. TensorFlow/GPU versions can affect exact numerical outcomes despite using one fixed seed; record the runtime setup.

### Pre-submission checklist

- [x] Run all four conditions on the **same manifest** and fixed budget.
- [x] Visually review any potential cross-split duplicate images (manual check).
- [x] Confirm 5 class names printed from TFDS and verify 60/20/20 per class.
- [x] Confirm A and A-D each have 25,829 parameters and identical shapes.
- [x] Verify fine-tuning weight delta > tolerance and BatchNorm frozen.
- [x] Include full 100-test-image clean/blur/gray tables, confusion matrices and curves.
- [ ] Include CPU inference timing and 4–6-page final report.
- [x] Replace report interpretation TODOs with **actual class-level error analysis**.
- [ ] Each teammate reviews their own role and the other model family for discussion.

## Sources and attribution

- **UC Merced / TFDS official catalog:** https://www.tensorflow.org/datasets/catalog/uc_merced (source description, terms and citation; verify applicable use terms).
- Yang, Y. & Newsam, S. (2010). *Bag-of-Visual-Words and Spatial Extensions for Land-Use Classification*, SIGSPATIAL.
- Sandler, M. et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, CVPR.
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*, ICCV.
- TensorFlow transfer learning guide: https://www.tensorflow.org/guide/keras/transfer_learning.

The implementation was prepared with AI coding assistance and must be inspected, executed and interpreted by the named students. The reported metrics come from successful GitHub Actions run 4.
