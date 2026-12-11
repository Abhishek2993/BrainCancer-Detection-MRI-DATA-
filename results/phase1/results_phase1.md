## Phase 1 results

Ensemble of 3 MobileNetV2 models · internal test 904 images · Figshare external 2132 glioma/meningioma slices (2 duplicates of training-dataset images excluded)

Run: 2026-12-11 10:59 UTC · no GPU (CPU only) · TensorFlow 2.22.0 · Python 3.13.18

### A. Deep ensemble (internal test set)

|  | accuracy | macro_f1 | macro_auroc | nll | ece | ece_after_T |
|---|---|---|---|---|---|---|
| seed_0 | 0.954 | 0.954 | 0.996 | 0.129 | 0.020 | 0.018 |
| seed_1 | 0.969 | 0.969 | 0.997 | 0.106 | 0.014 | 0.009 |
| seed_2 | 0.956 | 0.956 | 0.996 | 0.129 | 0.017 | 0.016 |
| ensemble (3 members) | 0.963 | 0.963 | 0.997 | 0.110 | 0.013 | 0.017 |

**Selective classification (AURC, lower is better):** max probability: 0.0047, -total entropy: 0.0047, -epistemic (disagreement): 0.0070

### B. Conformal prediction (internal test set)

|  | target | coverage | avg_set_size | singleton_rate | empty_rate | cov Glioma | cov Meningioma | cov Brain tumour (unspecified type) |
|---|---|---|---|---|---|---|---|---|
| LAC, α=0.1 | 0.900 | 0.921 | 0.937 | 0.937 | 0.063 | 0.947 | 0.834 | 0.983 |
| APS (randomised), α=0.1 | 0.900 | 0.908 | 1.023 | 0.830 | 0.074 | 0.923 | 0.910 | 0.891 |
| LAC, class-conditional, α=0.1 | 0.900 | 0.910 | 0.930 | 0.930 | 0.070 | 0.913 | 0.963 | 0.855 |
| LAC, α=0.05 | 0.950 | 0.962 | 0.998 | 0.998 | 0.002 | 0.980 | 0.914 | 0.993 |
| APS (randomised), α=0.05 | 0.950 | 0.963 | 1.185 | 0.773 | 0.027 | 0.967 | 0.967 | 0.957 |
| LAC, class-conditional, α=0.05 | 0.950 | 0.971 | 1.058 | 0.938 | 0.002 | 0.970 | 0.993 | 0.950 |

### C. External validation: Figshare (glioma + meningioma)

|  | internal test | Figshare (external) | Figshare, patient level |
|---|---|---|---|
| n images | 601.000 | 2132.000 | 171.000 |
| accuracy (3-way argmax) | 0.947 | 0.778 | 0.830 |
| glioma sensitivity | 0.980 | 0.829 | 0.809 |
| meningioma sensitivity | 0.914 | 0.675 | 0.854 |
| predicted as 'brain_tumor' | 0.043 | 0.123 | 0.058 |
| glioma-vs-meningioma AUROC | 0.999 | 0.943 | 0.930 |
| ECE | 0.027 | 0.072 | 0.127 |
| conformal coverage (α=0.1) | 0.938 | 0.719 | 0.725 |
| avg set size | 0.960 | 0.838 | 0.865 |

Pituitary slices (unseen class) predicted as: Brain tumour (unspecified type) 96.5%, Meningioma 2.0%, Glioma 1.5%

### C2. Orientation check (Figshare, diagnostic only)

|  | as given (upright) | rotated 90° | rotated 180° | rotated 270° |
|---|---|---|---|---|
| accuracy (3-way argmax) | 0.778 | 0.869 | 0.662 | 0.875 |
| glioma sensitivity | 0.829 | 0.861 | 0.696 | 0.845 |
| meningioma sensitivity | 0.675 | 0.886 | 0.595 | 0.935 |
| predicted as 'brain_tumor' | 0.123 | 0.037 | 0.225 | 0.029 |
| glioma-vs-meningioma AUROC | 0.943 | 0.963 | 0.908 | 0.956 |

### D. Out-of-distribution rejection

|  | AUROC | FPR@95TPR | OOD accepted |
|---|---|---|---|
| CIFAR-10 (colour) · MSP | 0.740 | 0.819 | 0.849 |
| CIFAR-10 (colour) · Energy | 0.871 | 0.631 | 0.607 |
| CIFAR-10 (colour) · -Epistemic | 0.741 | 0.778 | 0.785 |
| CIFAR-10 (colour) · Mahalanobis | 1.000 | 0.000 | 0.000 |
| CIFAR-10 (grayscale) · MSP | 0.742 | 0.832 | 0.861 |
| CIFAR-10 (grayscale) · Energy | 0.877 | 0.608 | 0.586 |
| CIFAR-10 (grayscale) · -Epistemic | 0.752 | 0.779 | 0.788 |
| CIFAR-10 (grayscale) · Mahalanobis | 1.000 | 0.000 | 0.000 |
| Gaussian noise · MSP | 0.743 | 1.000 | 1.000 |
| Gaussian noise · Energy | 0.871 | 0.993 | 0.970 |
| Gaussian noise · -Epistemic | 0.778 | 0.990 | 0.993 |
| Gaussian noise · Mahalanobis | 1.000 | 0.000 | 0.000 |
| Figshare pituitary (unseen tumour type) · MSP | 0.641 | 0.922 | 0.929 |
| Figshare pituitary (unseen tumour type) · Energy | 0.711 | 0.839 | 0.824 |
| Figshare pituitary (unseen tumour type) · -Epistemic | 0.640 | 0.927 | 0.937 |
| Figshare pituitary (unseen tumour type) · Mahalanobis | 1.000 | 0.000 | 0.000 |
| Figshare glioma+meningioma (should be ACCEPTED) · MSP | nan | nan | 0.801 |
| Figshare glioma+meningioma (should be ACCEPTED) · Energy | nan | nan | 0.569 |
| Figshare glioma+meningioma (should be ACCEPTED) · -Epistemic | nan | nan | 0.811 |
| Figshare glioma+meningioma (should be ACCEPTED) · Mahalanobis | nan | nan | 0.051 |

### E. Grad-CAM vs tumour masks (Figshare)

|  | pointing_game | energy_in_mask | iou_area_matched | border_energy | chance energy (tumour area share) |
|---|---|---|---|---|---|
| Grad-CAM (all) | 0.143 | 0.044 | 0.052 | 0.155 | 0.021 |
| Grad-CAM (correct preds) | 0.174 | 0.051 | 0.064 | 0.131 | 0.021 |
| Grad-CAM (wrong preds) | 0.043 | 0.023 | 0.014 | 0.232 | 0.021 |
| centre-prior baseline | 0.218 | 0.045 | 0.078 | 0.126 | 0.021 |
| random baseline | 0.043 | 0.021 | 0.011 | 0.352 | 0.021 |
