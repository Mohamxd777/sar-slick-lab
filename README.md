# SAR Slick Lab — Keras / TensorFlow

Five-class SAR segmentation with a scratch U-Net and ImageNet-pretrained DeepLabV3+. This version uses Keras with the TensorFlow backend throughout: NHWC arrays, TensorFlow gradients, Keras AdamW, and portable `.keras` models. There is no PyTorch dependency.

**Start here:** [Kaggle interactive launch guide](KAGGLE_README.md) · [Downloadable notebook](SAR_Slick_Lab.ipynb) · [Local inference app](#streamlit-inference-app)

The Kaggle guide runs in the editor's interactive session to avoid starting a separate queued batch job. Free GPU allocation can still queue; CPU mode avoids requesting a GPU and runs more slowly. The notebook includes an explicit results download step.

## Migration

U-Net retains widths 24/48/96/192, a 384-channel bottleneck, bilinear skips and group normalization. DeepLab now uses the Keras Applications **ResNet50** encoder's stride-16 stage, rather than the original torchvision ResNet18. The encoder is trainable from epoch one. This is an architecture change: results are not directly comparable with the old encoder. The shared loader standardizes RGB using ImageNet means/stds; a serializable layer inside DeepLab restores RGB and applies ResNet50's required BGR centering. Inputs are `[batch,height,width,3]`, outputs are float32 logits `[batch,height,width,5]`; use `argmax(axis=-1)` for masks.

## Setup and full benchmark

Use Python 3.11–3.13. Install dependencies in a virtual environment:

```powershell
python -m pip install -r requirements.txt
python run.py --data data/oil-spill --out runs/final --epochs 16 --size 256 --batch 4 --device cpu
```

For NVIDIA acceleration, use a supported Linux/WSL2 TensorFlow installation or the Kaggle notebook and `--device cuda`. Modern TensorFlow does not support CUDA on native Windows. On Linux, install `tensorflow[and-cuda]` with a compatible NVIDIA driver. The runner rejects GPU requests if TensorFlow cannot see one; it does not silently fall back.

Download and extract [nabilsherif/oil-spill](https://www.kaggle.com/datasets/nabilsherif/oil-spill). Wrapper directories are supported. The loader requires 1,002 official train pairs and 110 official test pairs, matching stems under `train/images`, `train/labels`, `test/images`, `test/labels`. Masks use IDs 0–4 or the exact RGB palette below; unknown colors fail before training.

| ID | Class | RGB |
|---|---|---|
| 0 | Sea | 0,0,0 |
| 1 | Oil spill | 0,255,255 |
| 2 | Look-alike | 255,0,0 |
| 3 | Ship | 153,76,0 |
| 4 | Land | 0,153,0 |

The official training split becomes 852 training and 150 validation tiles using seed 42. All four experiments run for 16 epochs at 256×256, batch 4, learning rate 0.001 and AdamW weight decay 0.0001:

| Experiment | Model | Loss |
|---|---|---|
| unet-ce | U-Net | Cross-entropy |
| unet-balanced | U-Net | Weighted CE + 0.5 Dice |
| deeplab-ce | DeepLabV3+ / ResNet50 | Cross-entropy |
| deeplab-balanced | DeepLabV3+ / ResNet50 | Weighted CE + 0.5 Dice |

Class weights are `min(8,sqrt(max_count/count))`, calculated only from resized training masks. Weighted CE divides by the sum of pixel weights. Dice averages classes present in the batch. Images use bilinear resize, masks nearest neighbor; training flips and quarter-turns stay aligned. Test data is opened only after model selection. Test loss uses unweighted CE for all models.

## Progress, checkpoints and inference

Logs show image progress every 25 training batches and epoch timing / remaining time for the current experiment after each epoch. `progress.json` stores the latest epoch estimate. Estimates need actual measurements; first-epoch compilation overhead and architecture changes affect them.

Each experiment saves `best.keras` (earliest best validation mIoU) and `latest.keras` (model and optimizer). An embedded `sar_state.json` stores configuration, history and selection state in the same atomically replaced archive. Rerun the same command to resume completed epochs. Changed model/data configuration requires a new output folder. An interrupted epoch is repeated. `--train-only` postpones test access; `--experiment unet-ce --train-only` selects one configuration.

```python
import keras
import models, metrics  # Register the custom preprocessing layer and loss.
model = keras.models.load_model('runs/final/unet-ce/best.keras', compile=False)
# x: float32 RGB / 255, then (x - [.485,.456,.406]) / [.229,.224,.225]
labels = model(x, training=False).numpy().argmax(axis=-1)
```

## Streamlit inference app

The repository includes the validation-selected balanced U-Net checkpoint and a Streamlit interface for uploading SAR imagery, viewing the predicted mask and overlay, inspecting class coverage, and downloading the result.

```powershell
streamlit run streamlit_app.py
```

The deployed app runs inference at 256×256. It is a research demonstration, not an operational spill alert system.

Outputs include dataset audits, alignment preview, histories, loss/mIoU plots, checkpoints, normalized confusion plots, representative predictions and `results.json` with per-class IoU/Dice, mIoU and accuracy. Scores use the resized grid; tiny objects can disappear. A single tile-level split and seed do not quantify scene leakage or statistical uncertainty.

## Verification and Kaggle

```powershell
python smoke_fixture.py
python run.py --data data/synthetic --out runs/smoke --epochs 1 --batch 2 --size 32 --smoke --device cpu
python build_notebook.py
python -m pip install pytest
python -m pytest -q
```

Synthetic tiles check execution only and do not establish SAR performance. Import `SAR_Slick_Lab.ipynb` into Kaggle, attach `nabilsherif/oil-spill`, enable Internet, and use **Run All in the editor**. See [KAGGLE_README.md](KAGGLE_README.md) for accelerator settings, CPU fallback, saving outputs, and resuming. The notebook packages the same source and runs the full benchmark. Native `.keras` archives require the custom classes above when loaded in a fresh process.

The regression suite checks loss/void-label semantics, checkpoint and optimizer recovery, the packaged notebook, and the Streamlit upload flow with the shipped model, including coverage totals, downloads, overlay reruns, and invalid files. It does not rerun the official GPU benchmark.

The official training results are valid only once `results.json` is produced after all four full runs and held-out evaluation. Do not describe a smoke run or an in-progress run as fully trained.

## Official test-mask annotation defects

The official test set contains 337 non-palette pixels across img_0016, img_0032, img_0038 and img_0054. Training and validation still reject unknown colors. For held-out evaluation only, these pixels become void label 255 before nearest-neighbor resize and are excluded from loss and confusion counts. They are never assigned a guessed class. `test-audit.json` records original ignored pixels and each experiment in `results.json` records resized ignored pixels. Prediction previews render void labels gray.

## Completed official benchmark

All four runs completed 16 epochs on Kaggle T4 in 50m 6s. Evaluation completed separately in 5m 50s after excluding undefined test labels. Test mIoU: U-Net CE 54.84%, U-Net balanced 59.68%, DeepLab CE 55.23%, DeepLab balanced 54.94%. The validation-selected U-Net balanced checkpoint is at epoch 16. Its oil IoU is 48.44% and ship IoU 31.08%; ship segmentation remains limited. Weights, full metrics, predictions and report: https://www.kaggle.com/code/mohamedezzat777/sar-keras-evaluation/output . The original training notebook still records its post-training annotation-audit failure; the separate evaluation notebook records the successful final benchmark.

## Submission evidence

The repository now includes a self-contained copy of the official saved-run evidence so the work can be reviewed without relying on a live Kaggle session:

- `SAR_Keras_Evaluation.ipynb`: executed evaluation notebook with the complete JSON metrics and all official figures embedded.
- `SAR_Slick_Lab_Report.pdf`: final 12-page report with methods, all four result tables, per-class IoU/Dice, curve interpretation, confusion analysis and qualitative failure cases.
- `artifacts/final/results.json`: machine-readable held-out metrics and confusion matrices.
- `artifacts/final/*/history.png`: training and validation loss/mIoU curves.
- `artifacts/final/*/confusion.png`: normalized class-wise confusion matrices.
- `artifacts/final/*/predictions.png`: representative predictions, missed-ship examples and oil/look-alike failures.
- `RESULTS.md`: concise text summary of the official benchmark.
- `CONTRIBUTIONS.md`: sole-contributor statement covering the completed implementation, training, evaluation, documentation, testing, packaging, and deployment work.

The two Kaggle notebooks are currently private. Make them public or otherwise grant the instructor access before submitting their links.
