# Results: raw files from the first full run

Everything in the main README's Results section comes from the files in this folder. Nothing here was edited by hand except for replacing local file paths with placeholders such as `<outputs>` and `<venv>`.

## How the run was done

| | Phase 0 | Phase 1 | Phase 2 |
|---|---|---|---|
| Notebook | `Project_BCDCipynb.ipynb` | `Phase1_Rigour.ipynb` | `Phase2_Edge.ipynb` |
| Code version (commit) | `3cd8462` | `33bcb31` | `04df530` |
| Started (UTC) | 2026-12-09 | 2026-12-11 10:59 | 2026-12-11 11:13 |
| Wall time | 63 min | 11 min | 166 min |

- **Hardware:** a cloud container with 4 vCPUs (Intel Xeon @ 2.30 GHz) and 15 GB RAM, **no GPU**.
- **Software:** TensorFlow 2.22.0, Keras 3, Python 3.13.18.
- **How the notebooks were run:** headless with `nbclient`, with the same code a Colab *Run all* executes. The executed notebooks, including all printed output, are in [`notebooks/`](notebooks/).
- **Phase 1 was run twice** (the second time to add the orientation check). Apart from the new section, every number was identical.
- **Phase 2 trained each backbone with one seed.** The MobileNetV2 entry reuses the Phase 0 seed-0 model. ConvNeXt-Tiny was **not run**: about 7–15 minutes per epoch on this CPU made it impractical without a GPU.
- **"Colab CPU" in the Phase 2 files** is the notebook's fixed label for whatever machine ran it. Here that was the 4-vCPU cloud container above, not Colab and not an edge device. No Raspberry Pi or Jetson run has been done, so there is no `device_results.json`.

## Files

| Folder | Contents |
|---|---|
| `phase0/` | `results_summary.md`, per-seed and summary test metrics, model metadata (temperatures, selected seed), the exact train/val/test split (`split.csv`), and figures (confusion matrix, training curves, reliability diagram, near-duplicate examples) |
| `phase1/` | `results_phase1.md`, ensemble, conformal, external-validation, OOD and per-image Grad-CAM results, and figures (risk–coverage, Figshare confusion matrix, Grad-CAM examples, cross-dataset duplicate check) |
| `phase2/` | `results_phase2.md`, all backbone × precision variants (`variants.csv`), per-backbone evaluation, federated learning histories, and the trade-off figure |
| `notebooks/` | The executed notebooks for all three phases |

Trained models (`.keras`, `.tflite`) are not stored in the repository because of their size. They can be regenerated with the notebooks.
