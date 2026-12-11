Run: 2026-12-09 22:26 UTC · no GPU (CPU only) · TensorFlow 2.22.0 · Python 3.13.18

Data audit: 6056 readable images · 44 exact duplicates · 57 near-duplicate pairs · 6011 duplicate groups · 0 cross-class groups excluded (0 images) · split (train/val/test): 4246/906/904

Test set: 904 images · 3 seeds (0, 1, 2) · mean ± std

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
