# Official benchmark results

All results below come from the saved Kaggle GPU runs, not the synthetic smoke fixture. Four models were trained for 16 epochs at 256 x 256 with batch size 4, seed 42 and the same 852/150 train-validation split. The official 110-image test set was opened only after validation checkpoint selection.

## Overall comparison

| Experiment | Best epoch | Validation mIoU | Test mIoU | Pixel accuracy | Training time |
|---|---:|---:|---:|---:|---:|
| U-Net CE | 15 | 44.87% | 54.84% | 95.92% | 10m 51s |
| U-Net balanced | 16 | 54.11% | **59.68%** | 93.77% | 10m 50s |
| DeepLab CE | 16 | 49.14% | 55.23% | 95.69% | 11m 26s |
| DeepLab balanced | 16 | 53.12% | 54.94% | 90.13% | 11m 32s |

## Per-class test IoU

| Experiment | Sea | Oil spill | Look-alike | Ship | Land |
|---|---:|---:|---:|---:|---:|
| U-Net CE | 95.90% | 41.21% | 47.38% | 0.00% | 89.72% |
| U-Net balanced | 93.48% | **48.44%** | 46.60% | **31.08%** | 78.81% |
| DeepLab CE | 95.64% | 42.53% | **51.23%** | 2.71% | 84.06% |
| DeepLab balanced | 89.70% | 39.31% | 33.45% | 30.46% | 81.76% |

## Per-class test Dice/F1

| Experiment | Sea | Oil spill | Look-alike | Ship | Land |
|---|---:|---:|---:|---:|---:|
| U-Net CE | 97.91% | 58.37% | 64.29% | 0.00% | 94.58% |
| U-Net balanced | 96.63% | **65.27%** | 63.58% | **47.42%** | 88.15% |
| DeepLab CE | 97.77% | 59.68% | **67.75%** | 5.27% | 91.34% |
| DeepLab balanced | 94.57% | 56.43% | 50.13% | 46.70% | 89.96% |

## Interpretation

The balanced U-Net is the validation-selected and strongest held-out model. Compared with plain U-Net cross-entropy, weighted CE + Dice improved oil IoU by 7.23 percentage points and ship IoU by 31.08 points. Its lower pixel accuracy is not a regression in the assignment objective: the unweighted model earned high accuracy mainly by favoring dominant sea pixels and completely missed the ship class.

DeepLab CE produced the best look-alike IoU, but almost completely missed ships. Balancing recovered ship detection, while increasing false positives and reducing oil/look-alike performance enough to lower overall mIoU. The training curves are noisy for every validation run; U-Net CE shows the clearest late overfitting, with its best validation checkpoint at epoch 15 and a drop at epoch 16.

Qualitative evidence confirms the numerical findings. Thin oil boundaries are often fragmented or confused with look-alikes, and tiny ships can disappear after resizing. The balanced losses improve rare-class sensitivity but can over-segment dark formations.

## Annotation policy

Four official test masks contain 337 pixels whose RGB values do not belong to the documented palette. These pixels were converted to void label 255 before nearest-neighbor resizing. The 22 remaining void pixels on the 256 x 256 evaluation grid were excluded from loss and confusion counts; no class was guessed. Training and validation masks remained strict.
