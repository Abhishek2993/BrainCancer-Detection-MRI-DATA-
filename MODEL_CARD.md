# Model card: BCDC brain-tumour MRI classifier

*Following the structure of "Model Cards for Model Reporting" (Mitchell et al., 2019). The numbers come from the first full run of the notebooks (Phase 0 on 2026-12-09, Phases 1 and 2 on 2026-12-11; CPU only, 4 vCPUs, TensorFlow 2.22). The raw files are in [`results/`](results/).*

## Model details

| | |
|---|---|
| **Developer** | Abhishek Maurya (research and educational project) |
| **Version** | `bcdc` 0.4.0 |
| **Type** | Image classifier. Transfer-learned CNNs: MobileNetV2 by default, plus MobileNetV3, EfficientNetB0 and ConvNeXt-Tiny variants. Deployed either as a deep ensemble of seed models (Keras) or as a single TFLite model (FP32 / FP16 / INT8). |
| **Input** | One 2D brain MRI slice: PNG, JPEG, BMP, TIFF or single-frame DICOM, converted to RGB 224×224, with pixel values 0–255. |
| **Output** | Calibrated probabilities for 3 classes; a conformal **prediction set** (class-conditional, 90% target coverage); ensemble disagreement; an **out-of-distribution (OOD) rejection** for inputs unlike the training data (Keras bundles only); and a cited background report. |
| **Training** | Two stages: train the new head with the backbone frozen, then fine-tune the top 35% of the backbone with normalisation layers frozen. Early stopping on validation loss. Split grouped by near-duplicate images. |
| **License** | MIT |
| **Contact** | GitHub issues on this repository |

## Intended use

- **Intended:** research and education on trustworthy medical-image classification, including calibration, conformal prediction, OOD rejection, external validation, edge deployment and federated learning, plus demonstrations of these ideas.
- **Intended users:** students, researchers and engineers.

## Out-of-scope uses

- **Any clinical use**: diagnosis, triage, screening, or treatment decisions. This model is **not a medical device** and has not been clinically validated or approved by any regulator.
- **Deciding whether a tumour is present.** There is **no "no tumour" class**, so the model always names a tumour type for images it accepts.
- Use on CT, X-ray, other body parts, 3D volumes, or MRI sequences unlike the training data. The OOD gate is meant to reject these but is not guaranteed to.
- Use on patients from populations, hospitals or scanners not represented in the training data without new validation.

## Training data

- **Kaggle *Brain Cancer MRI* dataset** (`orvile/brain-cancer-mri-dataset`): 6,056 2D MRI images in 3 folders: `brain_glioma`, `brain_menin` and `brain_tumor`.
- The `brain_tumor` label's tumour type is **not documented** by the source, and it is shown as "Brain tumour (unspecified type)".
- **No patient IDs, no demographics, no scanner metadata** are provided. The dataset's demographic make-up (age, sex, ethnicity) is therefore **unknown**, and performance across groups **cannot be assessed**.
- **Preprocessing:** a duplicate audit: MD5 for exact copies, and near-duplicates confirmed by 32×32 thumbnail correlation ≥ 0.98 across flips and rotations, with a dHash as a fast candidate filter. Near-duplicates are grouped, and each group is kept entirely in train, validation or test, about 70 / 15 / 15. Label conflicts are dropped.

## Evaluation data

- **Internal test set:** a held-out 15% of the Kaggle dataset, split by duplicate group.
- **External test set:** the Figshare brain-tumour dataset (Cheng et al., 2015/2016), with 3,064 T1-weighted contrast-enhanced slices from 233 patients. Only glioma and meningioma are shared with the training classes. Slices that copy a training image are excluded first.
- **OOD sets:** CIFAR-10 photos (in colour and grayscale), noise, and Figshare pituitary tumours (an unseen tumour type).

## Metrics

Accuracy is not enough for this task. Missing a glioma is costlier than a false alarm, so the evaluation reports:

- per-class **sensitivity**, specificity and precision, plus one-vs-rest AUROC and macro-F1;
- **expected calibration error (ECE)** before and after temperature scaling;
- **conformal coverage** and average set size, overall and per class;
- **OOD** AUROC, FPR at 95% TPR, and the share of legitimate external scans wrongly rejected;
- **Grad-CAM localisation** against tumour masks (pointing game, energy-in-mask, IoU), compared with centre-prior and random baselines;
- for edge variants: model size, single-image latency, and agreement with FP32.

## Quantitative analyses

**Default model:** a deep ensemble of 3 MobileNetV2 seed models (Phase 1). Internal test: 904 held-out Kaggle images. External test: 2,132 Figshare glioma/meningioma slices from 171 patients. The external columns cover glioma and meningioma only, because Figshare has no `brain_tumor` class.

| | Internal test (all 3 classes) | Internal test (glioma + meningioma) | External, Figshare per slice | External, Figshare per patient |
|---|---|---|---|---|
| Accuracy | 96.3% | 94.7% | 77.8% | 83.0% |
| Glioma sensitivity | — | 98.0% | 82.9% | 80.9% |
| Meningioma sensitivity | — | 91.4% | 67.5% | 85.4% |
| ECE | 0.013 | 0.027 | 0.072 | 0.127 |
| Conformal coverage, 90% target | 91.0% | 93.8% | 71.9% | 72.5% |
| Average prediction-set size | 0.93 | — | — | — |

**Single models (Phase 0, internal test, mean ± std over 3 seeds):** accuracy 95.9 ± 0.8%, balanced accuracy 95.9 ± 0.8%, macro-F1 95.9 ± 0.8%, macro AUROC 0.997 ± 0.001. Sensitivity: glioma 97.8 ± 0.7%, meningioma 90.8 ± 1.5%, brain tumour (unspecified type) 99.2 ± 0.8%. ECE 0.017 ± 0.003 before and 0.022 ± 0.005 after temperature scaling.

**Other findings**

- **Orientation shortcut.** Rotating the Figshare slices by 90° or 270° raises external accuracy to 86.9% / 87.5%. The model partly relies on image orientation, which differs between the datasets.
- **OOD gate.** It accepted 0% of CIFAR-10 photos, noise and Figshare pituitary slices, but also only 5.1% of valid Figshare glioma/meningioma slices, and it wrongly rejected 5.8% of internal test images. It flags dataset shift, so it rejects most scans from a new hospital.
- **Grad-CAM.** Pointing game 0.143 against tumour masks, below a centre-prior baseline (0.218) and above random (0.043). The heatmaps do not show that the evidence lies on the tumour.
- **Selective classification.** Referring the 10% least confident cases lowers the error on the rest from 3.65% to 1.35%.

**Edge variants (Phase 2, one seed per backbone, internal test only):**

- The selected edge model, MobileNetV3-Large FP16, reached 97.7% accuracy at 6.09 MB. It has **not** been validated on Figshare.
- Full INT8 quantisation cost 1.2 points for MobileNetV2, but 9.2 for EfficientNetB0, 18.7 for MobileNetV3-Small and 28.1 for MobileNetV3-Large.
- Reusing FP32 conformal thresholds after INT8 quantisation dropped coverage to as low as 1.3%. After recalibration it was 89.8–93.4%.
- Latency was measured on a cloud CPU, not on an edge device. No Raspberry Pi / Jetson run has been done yet.

The full tables are in the README's Results section and in [`results/`](results/).

## Ethical considerations

- **Risk of over-trust.** A confident-looking label next to a scan can be mistaken for a diagnosis. The demo, API and reports state on every output that this is not a diagnosis. They show prediction sets rather than a single label, and refuse inputs unlike the training data.
- **No invented medical claims.** The explanation report only quotes curated passages from cited sources (WHO 2021 CNS classification, EANO guidelines, NCI PDQ, CBTRUS). It frames them as background and *questions to ask a doctor*. It gives **no** cost, hospital or doctor recommendations.
- **Privacy.** Uploaded images are processed in memory and not stored. For DICOM uploads, only technical fields (modality, size) are read into responses; patient fields are never returned or logged.
- **Fairness.** Without demographic data, performance gaps between patient groups cannot be measured. This is a known, unaddressed risk.
- **Federated learning** (Phase 2) is a simulation. It is not a privacy guarantee without secure aggregation or differential privacy.

## Caveats and recommendations

- Internal scores may be **optimistic**, because different slices of the same patient can fall in both train and test (there are no patient IDs).
- Expect a **performance drop on new hospitals and scanners**. On Figshare, accuracy fell from 94.7% to 77.8% per slice for glioma and meningioma.
- The model **partly relies on image orientation**. Rotating the external slices by 90° or 270° raised accuracy to 86.9% / 87.5%. Inputs should match the training orientation until the model is retrained with rotations.
- Conformal coverage is only guaranteed for data like the calibration set. **Recalibrate** after changing the model (e.g. INT8 quantisation) or the data source.
- The OOD gate has been tested on examples, not proven in general. It also rejects most valid scans from a new hospital (only 5.1% of Figshare glioma/meningioma slices accepted).
- Grad-CAM shows *where* evidence is, not *how* the model decides. On Figshare it did not beat a centre-prior baseline, so it is not evidence that the model looks at the tumour.
- **Recommended before any real-world study:** patient-level splits, multi-site external validation, a reader study with radiologists, subgroup analysis, and regulatory review.
