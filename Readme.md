# BCDC: Brain Cancer Detection & Classification

### Trustworthy, edge-ready 3-class brain-tumour MRI classification: leakage-aware evaluation, external validation, calibrated uncertainty, conformal prediction, OOD rejection, verified explanations, INT8 edge deployment, federated learning, plus a CLI, REST API and demo with DICOM input and cited explanation reports

[![tests](https://github.com/Abhishek2993/BrainCancer-Detection-MRI-DATA-/actions/workflows/tests.yml/badge.svg)](https://github.com/Abhishek2993/BrainCancer-Detection-MRI-DATA-/actions/workflows/tests.yml) [![docker](https://github.com/Abhishek2993/BrainCancer-Detection-MRI-DATA-/actions/workflows/docker.yml/badge.svg)](https://github.com/Abhishek2993/BrainCancer-Detection-MRI-DATA-/actions/workflows/docker.yml) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras%203-orange) ![Model](https://img.shields.io/badge/Models-MobileNetV2%20%7C%20V3%20%7C%20EfficientNetB0-purple) ![Edge](https://img.shields.io/badge/Edge-TFLite%20%2F%20LiteRT%20INT8-teal) ![Platform](https://img.shields.io/badge/Platform-Google%20Colab-blue) ![Status](https://img.shields.io/badge/Status-results%20published%20(CPU%20run%2C%202026--12)-brightgreen) ![API](https://img.shields.io/badge/API-FastAPI-009688) ![Demo](https://img.shields.io/badge/Demo-Gradio-orange) ![License](https://img.shields.io/badge/License-MIT-green)

| Notebook | Open |
|---|---|
| **Phase 0:** training and evaluation (`Project_BCDCipynb.ipynb`) | <a href="https://colab.research.google.com/github/Abhishek2993/BrainCancer-Detection-MRI-DATA-/blob/main/Project_BCDCipynb.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> |
| **Phase 1:** rigour (`Phase1_Rigour.ipynb`) | <a href="https://colab.research.google.com/github/Abhishek2993/BrainCancer-Detection-MRI-DATA-/blob/main/Phase1_Rigour.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> |
| **Phase 2:** edge deployment and federated learning (`Phase2_Edge.ipynb`) | <a href="https://colab.research.google.com/github/Abhishek2993/BrainCancer-Detection-MRI-DATA-/blob/main/Phase2_Edge.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> |

---

> ⚠️ **Disclaimer:** BCDC is a research and educational project. It is **not** a medical device and must not be used for diagnosis. The model has **no "no tumour" class**: it assumes a tumour is present and only estimates which of three labels fits best. Always consult a qualified medical professional.

---

## Overview

BCDC classifies a 2D brain MRI slice into one of the three classes in the Kaggle *Brain Cancer MRI* dataset, using transfer-learned **MobileNetV2** models.

Most student projects aim for the highest possible accuracy number. This one aims for an **honest, reproducible** number and a model that knows its limits:

- **Phase 0 (correctness):** duplicate audit, leakage-aware split, held-out test set, multi-seed results, clinically relevant per-class metrics, calibrated confidence.
- **Phase 1 (rigour):** a deep ensemble with uncertainty estimates, **conformal prediction sets** with a coverage guarantee, **external validation** on a second dataset from different hospitals, **out-of-distribution rejection**, and **Grad-CAM checked against radiologist tumour masks**.
- **Phase 2 (edge):** five lightweight backbones × four TFLite precisions (FP32, FP16, dynamic, **INT8**). For each variant: accuracy, glioma sensitivity, **calibration and conformal coverage**, size and latency, plus a Pareto front. Includes a **Raspberry Pi / Jetson benchmark bundle** and a **federated learning** simulation of hospitals training together without sharing scans.
- **Phase 3 (product):**
  - an installable package with a **`bcdc` command-line tool** (split → train → calibrate → predict → serve), YAML configs and experiment tracking (local, MLflow or Weights & Biases);
  - **deployment bundles**, a **FastAPI** backend and a **Gradio** demo for Hugging Face Spaces, all accepting **DICOM** input;
  - a **retrieval-grounded explanation report** that quotes only cited sources;
  - a **[model card](MODEL_CARD.md)**.

See the [Roadmap](#roadmap) for what comes next.

---

## Repository layout

```
├── Project_BCDCipynb.ipynb   # Phase 0: audit, split, train (multi-seed), evaluate, calibrate
├── Phase1_Rigour.ipynb       # Phase 1: ensemble, conformal, external validation, OOD, Grad-CAM
├── Phase2_Edge.ipynb         # Phase 2: backbones × quantisation trade-offs, edge bundle, federated learning
├── MODEL_CARD.md             # intended use, out-of-scope use, data, metrics, ethics, caveats
├── Dockerfile                # API image (FastAPI + uvicorn, non-root, health check)
├── constraints-docker.txt    # exact package versions for reproducible images
├── .github/workflows/        # CI: tests.yml (pytest on Python 3.11/3.12, notebook check), docker.yml
├── scripts/check_notebooks.py  # CI check: notebooks have no stored outputs and their code parses
├── pyproject.toml            # installable package: pip install -e ".[all]" -> `bcdc` command
├── configs/                  # YAML training configs (one per backbone)
├── spaces/                   # Hugging Face Space (Gradio demo): app.py, README, requirements
├── bcdc/                     # the Python package (used by the notebooks, CLI, API and demo)
│   ├── data.py               #   dataset discovery, image loading, duplicate hashing / matching
│   ├── model.py              #   model architecture, features and logits from saved models
│   ├── metrics.py            #   metrics, ECE, temperature scaling, risk–coverage
│   ├── ensemble.py           #   ensemble averaging, aleatoric / epistemic uncertainty
│   ├── conformal.py          #   split-conformal sets: LAC, APS, class-conditional
│   ├── ood.py                #   MSP, energy and Mahalanobis OOD scores + metrics
│   ├── gradcam.py            #   Grad-CAM + pointing game, energy-in-mask, IoU, baselines
│   ├── figshare.py           #   loader for the Figshare (Cheng et al.) dataset
│   ├── backbones.py          #   MobileNetV2/V3, EfficientNetB0, ConvNeXt-Tiny with correct input scaling
│   ├── train.py              #   shared two-stage transfer-learning recipe
│   ├── edge.py               #   TFLite export (FP32/FP16/dynamic/INT8), inference, latency, Pareto front
│   ├── federated.py          #   FedAvg / FedProx, IID and Dirichlet (non-IID) hospital splits
│   ├── split.py              #   data audit + leakage-aware split (Phase 0 logic as a library)
│   ├── tracking.py           #   experiment tracking: local JSON, MLflow, Weights & Biases
│   ├── deploy.py             #   deployment bundles: models + temperature + conformal + OOD settings
│   ├── inference.py          #   Predictor used by the CLI, API and demo
│   ├── dicom.py              #   DICOM -> image (modality LUT, VOI window, MONOCHROME1), no patient fields
│   ├── report.py             #   retrieval-grounded explanation report with citations
│   ├── knowledge/kb.json     #   curated, cited background passages (WHO CNS5, EANO, NCI PDQ, CBTRUS)
│   ├── api.py · demo.py      #   FastAPI backend · Gradio demo
│   └── cli.py                #   the `bcdc` command
├── edge/
│   └── run_on_device.py      # standalone benchmark for Raspberry Pi / Jetson (NumPy + LiteRT only)
├── tests/                    # unit tests (pytest), run without any dataset
├── requirements.txt
└── LICENSE
```

---

## Phase 0: training and evaluation

`Project_BCDCipynb.ipynb` runs top to bottom in Google Colab:

| Step | What happens |
|---|---|
| **1. Data audit** | Counts images per class, image modes and sizes. Finds **exact duplicates** (MD5) and **near-duplicates**: a 64-bit dHash nominates candidate pairs, and a pair counts only if its 32×32 thumbnails also correlate at ≥ 0.98, across all 8 flips/90° rotations. (A hash-only rule chained thousands of different slices into one group on this dataset.) |
| **2. Leakage-aware split** | Near-duplicates are merged into groups, and each group goes entirely into **train, validation or test** (~70/15/15, stratified by class). Copies filed under two different classes are dropped. The split is saved to `outputs/split.csv`. |
| **3. Model** | MobileNetV2 (ImageNet weights). Preprocessing is built into the model and scales inputs to **[-1, 1]**, the range MobileNetV2 was pretrained on. Training-only augmentation: flip, small rotation, zoom, contrast. |
| **4. Two-stage training** | Stage 1 trains the new head with the backbone frozen (Adam 1e-3). Stage 2 unfreezes the backbone from layer 100 up (BatchNorm stays frozen) with Adam 1e-5. Early stopping on validation loss, best weights restored. |
| **5. Multiple seeds** | The whole training run is repeated for each seed in `TRAIN_SEEDS` (default 3; use 5 for final numbers). All metrics are reported as **mean ± std**. |
| **6. Evaluation (test set)** | Accuracy, balanced accuracy, macro-F1, per-class **sensitivity / specificity / precision**, one-vs-rest **AUROC**, confusion matrix, and expected calibration error (**ECE**). |
| **7. Calibration** | **Temperature scaling** fitted on the validation set only. Reliability diagrams before and after. |
| **8. Inference** | `predict_image()` accepts any image mode (RGBA, grayscale, palette), applies softmax **once**, reports calibrated probabilities, says **"uncertain"** below 70%, and warns when an input is in colour and so unlikely to be an MRI. |
| **9. Save** | The validation-selected model, **every seed's model** (`outputs/models/seed_<n>.keras`, used as the Phase 1 ensemble), the split and the metadata. In Colab, `outputs/` is also copied to Google Drive (`MyDrive/BCDC/outputs`). |

---

## Phase 1: rigour

`Phase1_Rigour.ipynb` loads the Phase 0 models from Google Drive and answers five questions:

| Section | Question | How |
|---|---|---|
| **A. Deep ensemble** | Does combining the seed models help, and does the ensemble know when it's unsure? | Average the members' probabilities, then apply one temperature. Split uncertainty into *aleatoric* (the case is ambiguous) and *epistemic* (the members disagree). Risk–coverage curve and AURC: how fast the error falls if the least-certain cases are referred to a human. |
| **B. Conformal prediction** | Can the model output a *set* of labels that contains the true class ≥ 90% (or 95%) of the time? | Split-conformal **LAC**, **APS** and **class-conditional LAC**, which guarantees coverage *for each tumour type separately*. Reports coverage, average set size and per-class coverage. |
| **C. External validation** | How much does performance drop on a different dataset? | Test on the **Figshare** dataset (Cheng et al.: 3,064 slices, 233 patients, other hospitals). Uses the classes both datasets share (glioma, meningioma), at image and **patient** level, comparing internal vs external accuracy, sensitivity, AUROC, calibration and conformal coverage. Figshare slices that copy a training image are **excluded** first (32×32 thumbnail correlation ≥ 0.98 with any training image, across all flips and rotations). |
| **D. OOD rejection** | Can it say *"this isn't like my training MRIs"* instead of guessing? | Compares **MSP**, **energy**, **ensemble disagreement** and **Mahalanobis** (feature-space) scores on colour and **grayscale** CIFAR-10 photos, noise, and an **unseen tumour type** (Figshare pituitary). Threshold set to keep 95% of validation images. It also measures how many *legitimate* external scans get wrongly rejected. |
| **E. Verified explainability** | Do Grad-CAM heatmaps actually fall on the tumour? | Compared with radiologist **tumour masks**: pointing game, energy-in-mask, area-matched IoU and border energy. Each is benchmarked against a **centre-prior** and a **random** baseline. |

The validation set is split in two, by duplicate group:

- **val-A** fits the temperature and the OOD threshold.
- **val-B** calibrates the conformal sets.

The two halves are kept separate so that the conformal guarantee holds.

Phase 1 ends with `predict_image_v2()`, which runs four steps:

1. **OOD gate:** rejects the image, with no prediction, if it doesn't look like a training MRI.
2. **Ensemble probabilities,** calibrated with the ensemble temperature.
3. **Conformal prediction set** at 90% coverage, e.g. *{Glioma, Meningioma}* when the model can't tell them apart.
4. **Member disagreement** (epistemic uncertainty), reported alongside the result.

Outputs are written to `outputs/phase1/` (on Drive in Colab). They include `results_phase1.md` with every table, ready to paste, plus the deployed conformal and OOD settings and figures.

---

## Phase 2: edge-efficient, trustworthy diagnosis

`Phase2_Edge.ipynb` uses the same split and training recipe as Phase 0:

| Section | What it does |
|---|---|
| **A. Backbone benchmark** | Trains **MobileNetV2, MobileNetV3-Small, MobileNetV3-Large, EfficientNetB0 and ConvNeXt-Tiny**, each with the input scaling it was pretrained with. The Phase 0 MobileNetV2 is reused. Models are saved to Drive as they finish, so an interrupted run can resume. |
| **B. Quantisation** | Exports each model to TensorFlow Lite as **FP32, FP16, dynamic-range and full INT8**. INT8 is calibrated on 200 training images and takes uint8 RGB input. |
| **C. Trade-offs** | For every variant: test accuracy, macro-F1, **glioma sensitivity**, ECE (after a per-variant temperature), **class-conditional conformal coverage and set size**, agreement with FP32, file size, and single-image CPU latency (1 and 4 threads). Plots accuracy, calibration and set size against latency and size, and marks the **Pareto front**. Also tests whether **conformal thresholds survive INT8** or must be recalibrated. The deployed model is the most accurate on *validation* within a latency budget. |
| **D. Edge bundle** | `bcdc_edge_bundle.zip` contains the INT8 and FP16 models, 300 test images, the per-model temperatures and conformal thresholds, and `run_on_device.py`. On a **Raspberry Pi or Jetson** it measures real latency, accuracy, ECE and coverage with only `numpy` + `ai-edge-litert`. |
| **E. Federated learning** | Splits the training set across 4 simulated hospitals: **IID**, and **non-IID** with Dirichlet(0.5) label skew. Compares **centralised**, **FedAvg**, **FedProx** and **local-only** training, with the same model, learning rate and data passes. Reports accuracy, glioma sensitivity, calibration, conformal coverage and **communication cost**. |

Some INT8 graphs, such as MobileNetV3's hard-swish, fail to prepare in LiteRT's default XNNPACK CPU delegate. The code then falls back to the built-in kernels and says so in the results, because this changes real-device latency.

---

## Phase 3: product

The notebooks are for research. Phase 3 makes the same code usable outside Colab.

**Install**

```bash
pip install -e ".[all]"        # or pick extras: data, edge, dicom, api, demo, tracking, dev
```

**Command-line workflow**

| Command | What it does |
|---|---|
| `bcdc split --data DIR` | Data audit and leakage-aware split. Same algorithm as the Phase 0 notebook; writes `outputs/split.csv`. |
| `bcdc train --config configs/mobilenet_v2.yaml` | Two-stage training over several seeds. Writes `models/seed_<n>.keras`, metrics and `model_meta.json` in the notebooks' layout, so CLI and notebook outputs are interchangeable. Logs to `runs/` (local), MLflow or Weights & Biases (`tracking.backend` in the config). |
| `bcdc calibrate --artefacts outputs --out deploy` | Builds a **deployment bundle**: the ensemble temperature (val-A), class-conditional conformal thresholds (val-B), Mahalanobis OOD statistics and threshold, and an evaluation summary. `--tflite model.tflite` builds a single-model edge bundle instead; it has no OOD gate. |
| `bcdc predict scan.dcm --bundle deploy` | Prints the prediction and the explanation report (`--json` for machine-readable output). |
| `bcdc serve --bundle deploy` | Starts the **FastAPI** backend: `GET /health`, `GET /info`, `POST /predict` (multipart upload). Interactive docs at `/docs`. |
| `bcdc demo --bundle deploy` | Starts the **Gradio** demo locally. `spaces/` contains the same demo packaged for **Hugging Face Spaces**. |

Leaving out `--data` downloads the Kaggle dataset with `kagglehub`.

**What every prediction includes**

1. **OOD gate:** images unlike the training MRIs are refused, with no label.
2. **Calibrated probabilities** from the ensemble (or the TFLite model).
3. A **90% prediction set** (class-conditional conformal), e.g. *{Glioma, Meningioma}* when the model can't separate them.
4. **Warnings:** colour image, low confidence, non-MR DICOM, multi-frame DICOM.
5. A **grounded report.** Every background sentence is quoted verbatim from a curated passage, with a numbered citation: WHO 2021 CNS classification, EANO glioma and meningioma guidelines, NCI PDQ, CBTRUS. Passages are chosen by TF-IDF retrieval for the classes in the prediction set. There's no free-text generation, so the report can't invent medical claims. It ends with **questions to ask your doctor** and never gives cost, hospital or treatment advice.

**DICOM:** applies the rescale slope/intercept and the stored VOI window (or a percentile window), inverts MONOCHROME1 images, and takes the middle frame of multi-frame files. Only technical fields (modality, size) appear in responses; patient name, ID and similar fields are never returned or logged. Uploads are processed in memory and not stored.

**Docker (API):** the image serves the FastAPI backend on port 8000. It runs as a non-root user and has a built-in health check. The deployment bundle is **mounted at run time**, so one image serves any trained model:

```bash
docker build -t bcdc-api .
docker run --rm -p 8000:8000 -v "$PWD/deploy:/bundle:ro" bcdc-api      # then open http://localhost:8000/docs
```

Pre-built images are published by CI to `ghcr.io/abhishek2993/bcdc-api` (`latest` on `main`, plus a tag per commit and per release). Package versions are pinned by `constraints-docker.txt`. The image is about 3.7 GB, mostly TensorFlow (1.9 GB), which the Keras ensemble needs. To check the serving stack without a trained model, build a tiny untrained bundle with `python -m bcdc.smoke OUT_DIR`; CI does this on every run.

**Continuous integration** (GitHub Actions):

- **`tests.yml`** runs the unit tests on Python 3.11 and 3.12, and checks that the notebooks have no stored outputs and that their code parses. It runs on every push to `main` and every pull request.
- **`docker.yml`** builds the image, starts it with the untrained smoke bundle, and checks `/health`, `/info`, `/predict` and a rejected bad upload. Then it pushes the tested image to GHCR, except for pull requests.

**Model card:** [`MODEL_CARD.md`](MODEL_CARD.md) covers intended use, out-of-scope use, data (including what is *unknown*, such as demographics), metrics, ethical considerations and caveats.

---

## Datasets

**Training and internal test: [Brain Cancer MRI dataset](https://www.kaggle.com/datasets/orvile/brain-cancer-mri-dataset)** (Kaggle, `orvile/brain-cancer-mri-dataset`)

- 6,056 2D MRI images, downloaded automatically with `kagglehub`. No healthy class and no patient IDs.

| Folder | Shown as | Note |
|---|---|---|
| `brain_glioma` | Glioma | |
| `brain_menin` | Meningioma | |
| `brain_tumor` | Brain tumour (unspecified type) | The dataset doesn't say which tumour type this is, so it is **not** treated as pituitary. |

**External validation: [Figshare brain-tumour dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427)** (Cheng et al.), downloaded automatically by `bcdc.figshare` (~880 MB)

- 3,064 T1-weighted contrast-enhanced slices from 233 patients: glioma, meningioma and pituitary, with a tumour mask for every slice.
- Please cite: Cheng J. et al., *PLoS ONE* 10(10), 2015, and *PLoS ONE* 11(6), 2016.

**OOD examples:** CIFAR-10 test images (via `keras.datasets`) and synthetic noise.

---

## Results

All numbers below come from the first end-to-end run of the notebooks, on CPU only (4 vCPUs, no GPU), with TensorFlow 2.22 and Python 3.13. Phase 0 ran on 2026-12-09 at commit `3cd8462`; Phases 1 and 2 ran on 2026-12-11 at commits `33bcb31` and `04df530`. The raw results files, executed notebooks and figures are in [`results/`](results/), and a second run of Phase 1 reproduced every number exactly.

> **How to read these numbers.** The internal test set comes from the same Kaggle dataset as the training data and has no patient IDs, so internal scores may be optimistic. The Figshare external test is the more realistic estimate, and it is much lower.

### Data

- **Kaggle *Brain Cancer MRI* dataset:** 6,056 images in 3 classes (glioma 2,004, meningioma 2,004, `brain_tumor` 2,048), all 512×512.
- **Duplicate audit:** 44 exact duplicate files and 57 confirmed near-duplicate pairs (copies up to a flip or rotation), grouped into 6,011 groups. No group spans two classes, so no image was dropped.
- **Split** (by duplicate group, stratified by class): **4,246 train / 906 validation / 904 test.**

### Phase 0: single MobileNetV2 models (internal test set, 904 images, mean ± std over 3 seeds)

| Metric | Value |
|---|---|
| Accuracy (%) | 95.9 ± 0.8 |
| Balanced accuracy (%) | 95.9 ± 0.8 |
| Macro-F1 (%) | 95.9 ± 0.8 |
| Macro AUROC (one-vs-rest) | 0.997 ± 0.001 |
| ECE before → after temperature scaling | 0.017 ± 0.003 → 0.022 ± 0.005 |

| Class | Sensitivity (%) | Specificity (%) | Precision (%) | AUROC |
|---|---|---|---|---|
| Glioma | 97.8 ± 0.7 | 99.6 ± 0.7 | 99.2 ± 1.3 | 0.999 ± 0.000 |
| Meningioma | 90.8 ± 1.5 | 98.8 ± 0.7 | 97.4 ± 1.4 | 0.993 ± 0.001 |
| Brain tumour (unspecified type) | 99.2 ± 0.8 | 95.5 ± 0.6 | 91.8 ± 1.1 | 0.998 ± 0.001 |

- **Most errors are meningiomas predicted as `brain_tumor`** (23 of 301 for the selected seed), so meningioma is the weakest class. See the [confusion matrix](results/phase0/figures/confusion_matrix.png).
- **Temperature scaling did not improve calibration here.** The models were already well calibrated on the test set (ECE 0.017), and the temperatures fitted on validation data made test ECE slightly worse.
- **The [training curves](results/phase0/figures/training_curves.png) show overfitting during fine-tuning** (training accuracy close to 100%, validation 93–96%). Early stopping on validation loss limits it.

### Phase 1: ensemble, conformal prediction, external validation, OOD, Grad-CAM

**Deep ensemble of the 3 seed models (internal test set, 904 images)**

| | Accuracy | Macro-F1 | NLL | ECE |
|---|---|---|---|---|
| Ensemble (3 × MobileNetV2) | 96.3% | 96.3% | 0.110 | 0.013 |
| Best single model | 96.9% | 96.9% | 0.106 | 0.014 |

**Selective classification:** if the 10% least confident cases are referred to a human, the error on the remaining cases falls from 3.65% to 1.35% ([risk–coverage curve](results/phase1/figures/risk_coverage.png)).

**Conformal prediction** (class-conditional LAC, 90% target, calibrated on one half of the validation set):

- **Coverage 91.0%,** average set size 0.93.
- **Per class:** glioma 91.3%, meningioma 96.3%, `brain_tumor` 85.5% (below target).
- **7.0% of sets are empty** (no label is confident enough). Reports present these as "uncertain".

**External validation on Figshare** (Cheng et al.; 2,132 glioma/meningioma slices from 171 patients; 2 slices that copied training images were excluded):

| Glioma + meningioma cases | Internal test | Figshare, per slice | Figshare, per patient |
|---|---|---|---|
| Accuracy (3-way prediction) | 94.7% | **77.8%** | 83.0% |
| Glioma sensitivity | 98.0% | 82.9% | 80.9% |
| Meningioma sensitivity | 91.4% | **67.5%** | 85.4% |
| Glioma-vs-meningioma AUROC | 0.999 | 0.943 | 0.930 |
| ECE | 0.027 | 0.072 | 0.127 |
| Conformal coverage (90% target) | 93.8% | **71.9%** | 72.5% |

- **Performance drops substantially on data from another hospital,** and the conformal coverage guarantee does not hold under this dataset shift.
- **Image orientation explains a large part of the drop** (diagnostic check only; the models were not changed). Rotating the Figshare slices by 90° or 270° raises external accuracy to 86.9% / 87.5% and meningioma sensitivity to 88.6% / 93.5%. The two datasets store slices in different orientations, and the model has partly learned orientation as a shortcut. Training with 90° rotations is the planned fix.
- **Figshare pituitary tumours** (a type absent from training) were predicted as `brain_tumor` in 96.5% of cases. This hints, but does not prove, that the undocumented class is mostly pituitary tumours.

**Out-of-distribution rejection** (Mahalanobis distance on backbone features; the threshold keeps 95% of validation images):

| Input | Result |
|---|---|
| CIFAR-10 photos (colour and grayscale), Gaussian noise | 0% accepted (AUROC 1.000) |
| Figshare pituitary slices (unseen tumour type) | 0% accepted |
| **Figshare glioma/meningioma slices (should be accepted)** | **5.1% accepted** |
| Internal test images (should be accepted) | 5.8% wrongly rejected |

The gate reliably rejects non-MRI inputs, but it also rejects about 95% of valid scans from another hospital. It detects *dataset shift*, not just "not a brain MRI", so it is not usable as-is for new sites.

**Grad-CAM vs radiologist tumour masks** (600 Figshare slices; [examples](results/phase1/figures/gradcam_examples.png)):

| | Pointing game | Energy in mask | IoU (area-matched) |
|---|---|---|---|
| Grad-CAM | 0.143 | 0.044 | 0.052 |
| Centre-prior baseline | 0.218 | 0.045 | 0.078 |
| Random baseline | 0.043 | 0.021 | 0.011 |

**Negative result:** on external data the heatmaps beat a random map but **not** a centre-prior baseline, so they don't show that the model's evidence lies on the tumour.

### Phase 2: edge deployment and federated learning

Ran on 2026-12-11 at commit `04df530`, on the same 4-vCPU CPU as above, in 166 minutes. **Each backbone was trained once (one seed)**, so differences of about 1 point between backbones may be noise (Phase 0's seed-to-seed standard deviation was 0.8 points). Latency is batch-1 on that cloud CPU with 1 thread. It ranks the variants, but it is **not** an edge-device measurement.

**Backbones × TFLite precision** (internal test set, 904 images; conformal coverage at a 90% target, recalibrated for each variant):

| Backbone | Precision | Accuracy | Glioma sensitivity | ECE | Coverage / set size | Coverage, reusing FP32 thresholds | Size (MB) | Latency (ms) |
|---|---|---|---|---|---|---|---|---|
| MobileNetV2 | FP32 | 95.4% | 97.0% | 0.018 | 91.2% / 0.942 | — | 8.92 | 6.7 |
| MobileNetV2 | dynamic range | 96.0% | 96.0% | 0.022 | 91.4% / 0.941 | 90.6% | 2.55 | 9.7 |
| MobileNetV2 | INT8 | 94.1% | 97.0% | 0.028 | 91.9% / 0.954 | 88.1% | 2.74 | 5.1 |
| MobileNetV3-Small | FP32 | 93.9% | 92.7% | 0.017 | 91.6% / 0.935 | — | 3.78 | 1.5 |
| MobileNetV3-Small | FP16 | 93.9% | 92.7% | 0.014 | 91.7% / 0.935 | 91.8% | 1.98 | 1.6 |
| MobileNetV3-Small | INT8 | 75.2% | 51.3% | 0.141 | 91.6% / 1.144 | 35.7% | 1.25 | 7.5 † |
| MobileNetV3-Large | FP32 | 97.6% | 97.7% | 0.010 | 90.7% / 0.914 | — | 11.96 | 6.4 |
| **MobileNetV3-Large** | **FP16 (selected edge model)** | **97.7%** | **97.7%** | **0.010** | **91.0% / 0.915** | 91.2% | **6.09** | **5.0** |
| MobileNetV3-Large | INT8 | 69.5% | 87.0% | 0.074 | 91.9% / 1.664 | 1.3% | 3.53 | 18.9 † |
| EfficientNetB0 | FP32 | 90.9% | 95.0% | 0.011 | 92.5% / 0.983 | — | 16.10 | 15.6 |
| EfficientNetB0 | INT8 | 81.7% | 97.0% | 0.021 | 89.8% / 1.020 | 84.3% | 4.95 | 7.5 |
| ConvNeXt-Tiny | — | not run (too slow to train without a GPU) | | | | | | |
| Any model on a Raspberry Pi / Jetson | — | **not yet run** | | | | | | |

† XNNPACK could not run these INT8 models, so they fell back to slower built-in kernels.
All 20 variants (including the Keras originals and the remaining FP16/dynamic models) are in [`results/phase2/variants.csv`](results/phase2/variants.csv), with the trade-off plot in [`tradeoffs.png`](results/phase2/figures/tradeoffs.png).

- **Full INT8 quantisation is not safe by default.** It cost MobileNetV2 1.2 points of accuracy, but EfficientNetB0 lost 9.2, MobileNetV3-Small 18.7 and MobileNetV3-Large 28.1. FP16 and dynamic-range quantisation stayed within 1.7 points of FP32 for every backbone.
- **Conformal thresholds must be recalibrated after quantisation.** Reusing the FP32 thresholds dropped coverage to 1.3% (MobileNetV3-Large INT8) and 35.7% (MobileNetV3-Small INT8). After recalibration, coverage was 89.8–93.4% for every variant.
- **The selected edge model** (best validation accuracy within 100 ms on 1 thread) is MobileNetV3-Large FP16: 97.7% internal accuracy at 6.09 MB. It has **not** been validated on Figshare yet, so the Phase 1 orientation and dataset-shift problems may apply to it too.
- **EfficientNetB0 was the weakest backbone** (90.9% FP32) with the shared training recipe.

**Federated learning simulation** (MobileNetV2, 4 simulated hospitals, 15 rounds × 1 local epoch; internal test set):

| Setting | Accuracy | Glioma sensitivity | ECE | Coverage / set size | Communication (MB) |
|---|---|---|---|---|---|
| Centralised (all data pooled) | 95.7% | 97.3% | 0.021 | 93.0% / 0.94 | 0 |
| FedAvg, IID hospitals | 97.2% | 97.0% | 0.014 | 93.6% / 0.94 | 884.9 |
| FedAvg, non-IID hospitals | 94.5% | 98.0% | 0.017 | 92.6% / 0.95 | 884.9 |
| FedProx μ = 0.01, non-IID | 94.9% | 97.0% | 0.014 | 93.0% / 0.95 | 884.9 |
| Local only, IID (mean of 4) | 93.1% | 93.1% | 0.025 | 93.0% / 0.98 | 0 |
| Local only, non-IID (mean of 4) | 84.5% | 95.2% | 0.050 | 92.3% / 1.11 | 0 |

- **Federated training recovered most of the accuracy lost by training alone.** With non-IID hospitals, FedAvg and FedProx reached 94.5% and 94.9%, compared with 84.5% on average for a hospital training alone. The smallest hospital (139 images) reached only 56.5% on its own ([per-hospital files](results/phase2/federated/)).
- **Differences between centralised, FedAvg and FedProx are within noise.** Each setting is one run, scored after the last round, and validation accuracy moved by several points from round to round ([curves](results/phase2/figures/federated_curves.png)). FedAvg (IID) scoring above centralised is not evidence that federated training is better.
- **The hospitals are a split of one dataset** (label skew only, not different scanners), and there is no secure aggregation or differential privacy.


---

## How to run

1. Open **Phase 0** in Colab (badge above). Choose *Runtime → Change runtime type → **T4 GPU***, then *Run all*. The published run took 63 minutes for 3 seeds on a 4-vCPU CPU without a GPU, so a T4 should be faster. Allow Google Drive access when asked, so the models are saved to `MyDrive/BCDC/outputs`.
2. Open **Phase 1** in Colab, with the same GPU setting, and *Run all* (11 minutes on the same CPU). It clones this repo for the `bcdc` package, loads the Phase 0 models from Drive, and downloads Figshare and CIFAR-10.
3. Open **Phase 2** in Colab (T4 GPU) and *Run all*. The published run trained four backbones plus the federated runs in 166 minutes on CPU, with ConvNeXt-Tiny left out (set `BCDC_BACKBONES=mobilenet_v2,mobilenet_v3_small,mobilenet_v3_large,efficientnet_b0` to do the same). ConvNeXt-Tiny needs a GPU. Everything is saved to Drive as it finishes, so after a disconnect you can just *Run all* again.
4. **On a Raspberry Pi / Jetson:** copy `MyDrive/BCDC/outputs/phase2/bcdc_edge_bundle.zip` to the device, then:
   ```bash
   pip install numpy ai-edge-litert
   unzip bcdc_edge_bundle.zip && cd bcdc_edge_bundle
   python run_on_device.py --threads 4
   ```
5. Each notebook writes its results to `outputs/` (`results_summary.md`, `phase1/results_phase1.md`, `phase2/results_phase2.md`; the device script writes `device_results.json`). The published files are in [`results/`](results/).

All settings (seeds, split fractions, epochs, learning rates, duplicate thresholds, conformal α, OOD retention) are in each notebook's **Configuration** cell.

**Running locally:** `pip install -e ".[all]"` (or `pip install -r requirements.txt`). You'll need Kaggle API credentials for `kagglehub`. Then follow the `bcdc` workflow in [Phase 3](#phase-3-product). Unit tests (no datasets needed):

```bash
python -m pytest tests
```

---

## What changed from the first version

| Problem in v1 | Fix |
|---|---|
| README described 4 classes (incl. "No Tumour") and a trained ResNet50 | README matches the code: 3 classes, MobileNetV2 only. The untrained ResNet50 was removed. |
| `Rescaling(1/255)` fed pretrained backbones the wrong input range | Uses MobileNetV2's own scaling to [-1, 1], built into the model |
| Softmax applied twice, so every "confidence" fell between ~21% and 58% | Softmax applied once, plus temperature scaling |
| Only validation accuracy; `y_true`/`y_pred` collected but never used | Held-out test set, confusion matrix, per-class sensitivity/specificity, macro-F1, AUROC, ECE |
| Random image-level split, so duplicates could leak | Duplicate audit and a group-aware, stratified split |
| 3 epochs, 1 run | Two-stage training with early stopping, several seeds, mean ± std |
| RGBA/grayscale uploads crashed; any image got a confident label | Images converted to RGB; "uncertain" threshold; Phase 1 adds a feature-space OOD gate and conformal prediction sets |
| Hard-coded treatment costs and "best hospitals" shown as "Estimated Insights" | **Removed.** Unsourced figures don't belong next to a medical prediction. |

---

## Limitations

- **No patient-level split on the training dataset.** It has no patient IDs, so different slices of the same patient can still be split across train and test, which may make internal scores optimistic. Figshare *does* have patient IDs, so Phase 1 also reports patient-level external results.
- **External validation covers 2 of 3 classes.** Figshare has no `brain_tumor` class, and the training data has no pituitary class.
- **Figshare slices are converted** from raw MRI intensities to 8-bit with a per-slice percentile window. Part of any external performance drop may come from this conversion.
- **The cross-dataset duplicate check catches copied images, not shared patients.**
- **Conformal guarantees assume exchangeability:** they hold for data like the calibration set. On Figshare, coverage fell from the 90% target to 71.9%. Internally, the `brain_tumor` class was under-covered (85.5%) and 7.0% of prediction sets were empty.
- **The OOD gate rejects most scans from a new hospital.** It accepted only 5.1% of valid Figshare glioma/meningioma slices, so it flags dataset shift rather than only non-MRI inputs. It was also tested on examples only, not on, e.g., CT or X-ray images.
- **Grad-CAM did not beat a centre-prior baseline** on Figshare tumour masks, so the heatmaps are not evidence that the model looks at the tumour. The map is also coarse (7×7).
- **Orientation shortcut.** External accuracy rises from 77.8% to 86.9–87.5% when the Figshare slices are rotated by 90° or 270°, so the model partly relies on image orientation. The published models were not retrained to fix this.
- **Temperature scaling did not help** on this data (test ECE 0.017 → 0.022), and fine-tuning overfits (training accuracy close to 100%).
- **No healthy class.** The model always names a tumour type for images it accepts.
- **2D slices only:** no 3D, multi-sequence MRI (T1, T1ce, T2, FLAIR).
- **Phase 2 latency was measured on a cloud CPU, not on an edge device.** It only ranks the variants. No Raspberry Pi / Jetson run has been done yet.
- **The selected edge model (MobileNetV3-Large FP16) has not been externally validated,** and full INT8 quantisation badly hurt the MobileNetV3 and EfficientNetB0 models.
- **One training seed per backbone in Phase 2,** so small differences between backbones may be noise.
- **EfficientNetB0 stands in for EfficientNet-Lite,** which isn't in `keras.applications` and is designed to quantise better.
- **The federated learning is a single-machine simulation:** hospitals are a split of one dataset, and there's no secure aggregation or differential privacy.
- **The explanation report's knowledge base is small and hand-curated.** Its passages are general information paraphrased closely from the cited sources and have not yet been reviewed by a clinician.
- **TFLite bundles have no OOD gate,** because the exported graph returns only probabilities.

---

## Roadmap

### Phase 0: Correctness ✅
- [x] Correct MobileNetV2 preprocessing; single softmax; RGB conversion of uploads
- [x] README matches the code
- [x] Train / validation / test split, grouped by near-duplicate cluster (no patient IDs available; documented as a limitation)
- [x] Confusion matrix, per-class sensitivity and specificity, macro-F1, one-vs-rest AUROC
- [x] Two-stage training (frozen head → fine-tune top blocks), early stopping, multi-seed mean ± std
- [x] Temperature scaling and ECE
- [x] Publish the first full-run numbers in the Results table

### Phase 1: Rigour ✅ *(first full run 2026-12-11; follow-up items open)*
- [x] **External validation** on the Figshare T1-contrast set (Cheng et al.), at image and patient level, with cross-dataset duplicate exclusion
- [x] **Uncertainty:** deep ensemble with aleatoric/epistemic decomposition and selective classification (risk–coverage)
- [x] **Conformal prediction** (LAC, APS, class-conditional) with coverage measured internally and under dataset shift
- [x] **Out-of-distribution rejection** (MSP, energy, ensemble disagreement, Mahalanobis), tested on colour and grayscale natural images, noise and an unseen tumour type
- [x] **Verified explainability:** Grad-CAM vs tumour masks (pointing game, energy-in-mask, IoU), compared against centre-prior and random baselines
- [x] Publish the Phase 1 numbers in the Results table
- [ ] **Phase 1b: "no tumour" class** without dataset shortcuts: intensity normalisation, skull-stripping, and a check of whether the model can guess which dataset an image came from
- [ ] Remove the orientation shortcut found in Phase 1 (train with 90° rotations), then re-measure external validation
- [ ] Reduce the remaining external performance drop (e.g. intensity standardisation), and make the OOD gate accept valid scans from new hospitals

### Phase 2: Headline direction: edge-efficient, trustworthy diagnosis 🔄 *(first full run 2026-12-11; device run open)*
- [x] Benchmark lightweight backbones: MobileNetV2, MobileNetV3-Small/Large, EfficientNetB0 (EfficientNet-Lite stand-in)
- [ ] ConvNeXt-Tiny (code ready; not run, as it needs a GPU)
- [x] Publish the Phase 2 numbers in the Results table
- [x] TFLite export in FP32, FP16, dynamic-range and full INT8, with XNNPACK fallback detection
- [x] Plot accuracy, calibration, conformal set size and latency against each other; Pareto front; conformal coverage under INT8 (reused vs recalibrated thresholds)
- [x] Edge bundle + `run_on_device.py` benchmark (NumPy + LiteRT only)
- [x] Federated learning simulation: FedAvg and FedProx vs centralised and local-only, IID and non-IID hospitals, communication cost
- [ ] Run the bundle on a Raspberry Pi / Jetson and publish the device numbers
- [ ] ONNX Runtime export as a second deployment path
- [ ] Real multi-machine federation with Flower, plus secure aggregation / differential privacy
- [ ] Phase 1 external validation (Figshare) of the chosen edge model

*Alternatives considered: 3D segmentation on BraTS with MONAI/nnU-Net, or comparing medical foundation-model pretraining (RadImageNet, BiomedCLIP). Edge deployment was chosen because it best fits an AI + edge-computing background.*

### Phase 3: Product 🔄 *(code, CI and Docker complete; demo not yet deployed)*
- [x] Installable package and `bcdc` CLI: split, train (YAML configs, multi-seed), calibrate, predict, serve, demo
- [x] Experiment tracking: local JSON, MLflow, Weights & Biases
- [x] Deployment bundles (Keras ensemble with OOD gate, or a single TFLite model)
- [x] FastAPI backend and Gradio demo with DICOM input; Hugging Face Space files in `spaces/`
- [x] Model card
- [x] Retrieval-grounded, cited explanation report framed as *questions to ask your doctor*; no cost or doctor recommendations
- [ ] Deploy the Space with a trained bundle (after the first full training run)
- [x] CI: GitHub Actions for unit tests (Python 3.11/3.12) and notebook checks
- [x] Docker image for the API: pinned versions, non-root, health check, smoke-tested in CI and published to GHCR
- [ ] Have a clinician review the knowledge-base passages and report wording

The long-term goal is a write-up on cross-dataset generalisation and calibration of edge models, and later a model trained across many kinds of medical data.

---

## Tech stack

Python · TensorFlow / Keras 3 · MobileNetV2/V3 · EfficientNet · ConvNeXt · TensorFlow Lite / LiteRT · FastAPI · Gradio · pydicom · MLflow / W&B · scikit-learn · NumPy · pandas · Pillow · Matplotlib · h5py · SciPy · kagglehub · pytest · Google Colab

## License

[MIT](LICENSE)
