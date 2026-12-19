# Pneumonia detection on chest X-rays: transfer learning, explainability, calibration, in-browser inference

[![CI](https://github.com/razorvikram/chest-xray-pneumonia-cv/actions/workflows/ci.yml/badge.svg)](https://github.com/razorvikram/chest-xray-pneumonia-cv/actions/workflows/ci.yml)

**Live demo: https://razorvikram.github.io/chest-xray-pneumonia-cv/**. The model runs in your browser
(ONNX Runtime Web, 16 MB, cached after the first visit). There is no server, so it opens instantly and
images never leave your device.

[![Demo: X-ray analysis with heatmap, probability gauge and ground-truth check](docs/assets/demo.gif)](https://razorvikram.github.io/chest-xray-pneumonia-cv/)

> Research and portfolio project, **not a medical device**. Trained on one public, low-resolution
> paediatric dataset and not clinically validated. Do not use it for diagnosis.

## What it does

A CNN classifies a chest X-ray as **normal** or **pneumonia**. It shows a **class activation map**
of the regions that drove the prediction and reports a **calibrated probability**. A screening
threshold is chosen on validation data so that few pneumonia cases are missed.

![CAM gallery](figures/cam_gallery.png)

*Test-set images. The last column is a false positive, included on purpose. The heatmap on the
second normal image sits on the mediastinum rather than the lungs, at very low probability (0.03).*

## Results (held-out test set, 624 images: 234 normal / 390 pneumonia)

| Model | Init | Params | Test AUC (95% CI) | Acc @0.5 | Sensitivity* | Specificity* | ECE before → after T | Train time |
|---|---|---|---|---|---|---|---|---|
| **EfficientNet-B0** | ImageNet | 4.0 M | **0.997** (0.994–0.999) | **97.1%** | **99.5%** | 91.9% | 0.047 → **0.016** | 5.2 min |
| ResNet-18 | ImageNet | 11.2 M | 0.992 (0.984–0.997) | 96.2% | 98.2% | **94.9%** | 0.041 → 0.024 | 3.5 min |
| Small CNN (baseline) | scratch | 2.4 M | 0.987 (0.978–0.994) | 94.2% | 99.0% | 89.7% | 0.083 → 0.087 | 5.4 min |

\* At the **screening threshold**: the highest threshold that keeps validation sensitivity ≥ 95%.
It is fitted on validation data and applied to test data unchanged. Trained on an RTX 3050 laptop
GPU for 12 epochs with mixed precision. AUC confidence intervals come from 1,000 bootstrap resamples.

EfficientNet-B0 is deployed: it has the best AUC and calibration, and it is the smallest pretrained model.

![ROC and calibration](figures/roc_calibration.png)

### How to read these numbers

* **The test set is used exactly once.** Checkpoint selection (best validation AUC), the
  temperature and both thresholds are fitted on the 524 validation images.
* **Leakage audit** ([scripts/check_leakage.py](scripts/check_leakage.py)): no test image is an
  exact or near duplicate of a training image (highest correlation 0.945; near-duplicate cut-off
  0.98). It found **8 validation images that duplicate training images**. These could make
  validation AUC slightly optimistic, but they do not touch the test numbers.
  ([artifacts/leakage_report.json](artifacts/leakage_report.json))
* **Threshold trade-off.** At the screening threshold, EfficientNet misses 2 of 390 pneumonia cases
  and raises 19 false alarms out of 234 normals. At 0.5 the counts are 6 missed and 12 false alarms.
  For screening, a missed case usually costs more than a second look.
* **Calibration.** Temperature scaling is one scalar fitted on validation logits; it does not
  change the ranking or the AUC. For EfficientNet T = 0.68, which means the raw model was
  *under*-confident (the label smoothing during training explains this). The small CNN did not
  improve on test (0.083 → 0.087), so calibration fitted on validation is not guaranteed to transfer.
* **Limits.** PneumoniaMNIST contains paediatric images from a single source (Guangzhou), resized to
  224 px. Performance on adult or other-hospital X-rays is unknown and is likely lower. Results come
  from a single seed. The MedMNIST paper's benchmarks use a different training recipe, so compare
  with care.

## How it works

| Step | Detail |
|---|---|
| Data | [PneumoniaMNIST](https://medmnist.com/) (MedMNIST v2, CC BY 4.0) at 224×224, official splits 4,708 / 524 / 624 |
| Input | Grayscale input. The ImageNet stem's RGB filters are **summed into one channel**, so pretrained weights are kept without tripling the input |
| Augmentation | Small rotations, shifts, scaling and brightness/contrast. **No horizontal flips**, because the heart is on the left |
| Imbalance | 74% of the training set is pneumonia. Class-weighted cross-entropy, with label smoothing 0.05 |
| Training | AdamW, one-cycle LR, AMP fp16, 12 epochs, best epoch chosen by validation AUC; tracked in MLflow (`pneumonia-cxr`) |
| Explainability | The model is `features → global average pool → linear`, so the CAM is exact: the class-weight difference applied to the last feature map. It is computed **inside the model**, so the ONNX export returns it too |
| Export | `ExportWrapper` puts temperature scaling and softmax into the graph. A parity check against PyTorch gives max probability difference 1.2e-5 |
| Serving | Static page plus `onnxruntime-web` (WASM) on GitHub Pages: zero cost, no cold start, no image upload |

## Run it

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # or the CPU build
pip install -r requirements.txt
python train.py --model efficientnet_b0          # downloads the data on first run (~210 MB)
python train.py --model resnet18
python train.py --model small_cnn --no-pretrained --lr 1e-3
python scripts/check_leakage.py
python export.py --model efficientnet_b0         # docs/model.onnx, docs/meta.json, figures/
pytest -q tests
```

Serve `docs/` with any static server (`python -m http.server -d docs`) to run the demo locally.

## Repository layout

```
cxr/data.py       dataset loading, augmentation, preprocessing shared with the browser demo
cxr/models.py     backbones with 1-channel stem, CamNet (logits + CAM), ExportWrapper
cxr/metrics.py    thresholds, bootstrap AUC CI, ECE, temperature scaling
train.py          training + validation-only model selection + one-shot test evaluation
export.py         ONNX export, parity check, demo samples, figures
scripts/          leakage audit
docs/             GitHub Pages demo (index.html, model.onnx, meta.json, samples/)
tests/            CPU unit tests incl. ONNX-vs-PyTorch parity; CI also runs the shipped model
artifacts/        results.json per model (weights are not committed; ONNX is in docs/)
```

## Citation

Data: Yang, J. et al. *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical
image classification.* Scientific Data, 2023. Original images: Kermany, D. et al., Cell, 2018.
