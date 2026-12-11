## Phase 2 results

Internal test set: 904 images · image size 224×224 · latency measured on the Colab CPU (batch 1), not on an edge device

Run: 2026-12-11 11:13 UTC · no GPU (CPU only) · TensorFlow 2.22.0 · Python 3.13.18

### B–C. Backbones × precision (internal test set)

|  | accuracy | macro_f1 | glioma_sens | ece | coverage | coverage_reused_fp32_thresholds | set_size | agree_fp32 | size_mb | latency_1t_ms | latency_4t_ms | delegate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mobilenet_v2 · keras | 0.954 | 0.954 | 0.970 | 0.018 | 0.912 | nan | 0.942 | 1.000 | nan | nan | nan | nan |
| mobilenet_v2 · fp32 | 0.954 | 0.954 | 0.970 | 0.018 | 0.912 | 0.912 | 0.942 | 1.000 | 8.923 | 6.670 | 2.439 | xnnpack |
| mobilenet_v2 · fp16 | 0.954 | 0.954 | 0.970 | 0.016 | 0.906 | 0.909 | 0.937 | 1.000 | 4.549 | 8.130 | 2.366 | xnnpack |
| mobilenet_v2 · dynamic | 0.960 | 0.960 | 0.960 | 0.022 | 0.914 | 0.906 | 0.941 | 0.983 | 2.554 | 9.720 | 6.957 | xnnpack |
| mobilenet_v2 · int8 | 0.941 | 0.941 | 0.970 | 0.028 | 0.919 | 0.881 | 0.954 | 0.972 | 2.744 | 5.080 | 1.813 | xnnpack |
| mobilenet_v3_small · keras | 0.939 | 0.940 | 0.927 | 0.017 | 0.916 | nan | 0.935 | 1.000 | nan | nan | nan | nan |
| mobilenet_v3_small · fp32 | 0.939 | 0.940 | 0.927 | 0.017 | 0.916 | 0.916 | 0.935 | 1.000 | 3.781 | 1.518 | 0.883 | xnnpack |
| mobilenet_v3_small · fp16 | 0.939 | 0.940 | 0.927 | 0.014 | 0.917 | 0.918 | 0.935 | 0.998 | 1.981 | 1.641 | 1.125 | xnnpack |
| mobilenet_v3_small · dynamic | 0.931 | 0.932 | 0.893 | 0.014 | 0.934 | 0.864 | 0.975 | 0.959 | 1.153 | 2.229 | 1.537 | xnnpack |
| mobilenet_v3_small · int8 | 0.752 | 0.745 | 0.513 | 0.141 | 0.916 | 0.357 | 1.144 | 0.748 | 1.252 | 7.522 | 33.059 | builtin (XNNPACK failed) |
| mobilenet_v3_large · keras | 0.976 | 0.976 | 0.977 | 0.010 | 0.907 | nan | 0.914 | 1.000 | nan | nan | nan | nan |
| mobilenet_v3_large · fp32 | 0.976 | 0.976 | 0.977 | 0.010 | 0.907 | 0.907 | 0.914 | 1.000 | 11.958 | 6.401 | 1.961 | xnnpack |
| mobilenet_v3_large · fp16 | 0.977 | 0.977 | 0.977 | 0.010 | 0.910 | 0.912 | 0.915 | 0.997 | 6.088 | 4.961 | 1.964 | xnnpack |
| mobilenet_v3_large · dynamic | 0.971 | 0.971 | 0.980 | 0.015 | 0.907 | 0.893 | 0.912 | 0.991 | 3.335 | 6.920 | 5.098 | xnnpack |
| mobilenet_v3_large · int8 | 0.695 | 0.664 | 0.870 | 0.074 | 0.919 | 0.013 | 1.664 | 0.708 | 3.531 | 18.893 | 45.939 | builtin (XNNPACK failed) |
| efficientnet_b0 · keras | 0.909 | 0.908 | 0.950 | 0.011 | 0.925 | nan | 0.983 | 1.000 | nan | nan | nan | nan |
| efficientnet_b0 · fp32 | 0.909 | 0.908 | 0.950 | 0.011 | 0.925 | 0.925 | 0.983 | 1.000 | 16.099 | 15.566 | 6.802 | xnnpack |
| efficientnet_b0 · fp16 | 0.910 | 0.909 | 0.950 | 0.013 | 0.927 | 0.926 | 0.986 | 0.998 | 8.175 | 15.892 | 6.498 | xnnpack |
| efficientnet_b0 · dynamic | 0.926 | 0.925 | 0.963 | 0.017 | 0.920 | 0.910 | 0.975 | 0.957 | 4.599 | 18.793 | 13.072 | xnnpack |
| efficientnet_b0 · int8 | 0.817 | 0.803 | 0.970 | 0.021 | 0.898 | 0.843 | 1.020 | 0.866 | 4.950 | 7.500 | 3.758 | xnnpack |

**Pareto front** (accuracy ↑, latency ↓, size ↓)

|  | accuracy | ece | coverage | set_size | size_mb | latency_ms |
|---|---|---|---|---|---|---|
| mobilenet_v2 · dynamic | 0.960 | 0.022 | 0.914 | 0.941 | 2.554 | 9.720 |
| mobilenet_v2 · int8 | 0.941 | 0.028 | 0.919 | 0.954 | 2.744 | 5.080 |
| mobilenet_v3_small · fp32 | 0.939 | 0.017 | 0.916 | 0.935 | 3.781 | 1.518 |
| mobilenet_v3_small · fp16 | 0.939 | 0.014 | 0.917 | 0.935 | 1.981 | 1.641 |
| mobilenet_v3_small · dynamic | 0.931 | 0.014 | 0.934 | 0.975 | 1.153 | 2.229 |
| mobilenet_v3_large · fp16 | 0.977 | 0.010 | 0.910 | 0.915 | 6.088 | 4.961 |
| mobilenet_v3_large · dynamic | 0.971 | 0.015 | 0.907 | 0.912 | 3.335 | 6.920 |

**INT8 vs FP32**

|  | Δ accuracy (int8 − fp32) | Δ ECE (int8 − fp32) | coverage int8, recalibrated | coverage int8, reused fp32 thresholds |
|---|---|---|---|---|
| efficientnet_b0 | -0.092 | 0.010 | 0.898 | 0.843 |
| mobilenet_v2 | -0.012 | 0.010 | 0.919 | 0.881 |
| mobilenet_v3_large | -0.281 | 0.063 | 0.919 | 0.013 |
| mobilenet_v3_small | -0.187 | 0.124 | 0.916 | 0.357 |

**Selected edge model** (best val-A accuracy within 100 ms on 1 CPU thread): `mobilenet_v3_large_fp16`

**IID partition**

|  | Glioma | Meningioma | Brain tumour (unspecified type) |
|---|---|---|---|
| hospital 1 | 341 | 357 | 364 |
| hospital 2 | 345 | 350 | 367 |
| hospital 3 | 354 | 336 | 371 |
| hospital 4 | 364 | 359 | 338 |

**non-IID partition**

|  | Glioma | Meningioma | Brain tumour (unspecified type) |
|---|---|---|---|
| hospital 1 | 787 | 242 | 102 |
| hospital 2 | 78 | 60 | 1 |
| hospital 3 | 51 | 102 | 919 |
| hospital 4 | 488 | 998 | 418 |

### E. Federated learning (internal test set)

|  | accuracy | macro_f1 | glioma_sens | ece | coverage | set_size | communication_mb |
|---|---|---|---|---|---|---|---|
| centralised | 0.957 | 0.957 | 0.973 | 0.021 | 0.930 | 0.945 | 0.000 |
| FedAvg (IID) | 0.972 | 0.972 | 0.970 | 0.014 | 0.936 | 0.944 | 884.860 |
| FedAvg (non-IID) | 0.945 | 0.945 | 0.980 | 0.017 | 0.926 | 0.951 | 884.860 |
| FedProx μ=0.01 (non-IID) | 0.949 | 0.949 | 0.970 | 0.014 | 0.930 | 0.950 | 884.860 |
| local only (IID, mean) | 0.931 | 0.931 | 0.931 | 0.025 | 0.930 | 0.983 | 0.000 |
| local only (non-IID, mean) | 0.845 | 0.816 | 0.952 | 0.050 | 0.923 | 1.107 | 0.000 |
