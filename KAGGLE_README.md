# Launch SAR Slick Lab on Kaggle

This guide runs the project **inside the notebook editor's interactive session**, avoiding the separate batch job started by **Save Version → Save & Run All**. Kaggle can still queue the initial allocation of a free GPU; no project setting can bypass its capacity limits. For a route that does not request a GPU, select **Accelerator → None** and run on CPU. CPU training is substantially slower and can exceed a session's limits.

## 1. Import the notebook

1. Download [`SAR_Slick_Lab.ipynb`](SAR_Slick_Lab.ipynb) from this repository using GitHub's **Download raw file** button.
2. Open [Kaggle Code](https://www.kaggle.com/code), choose **New Notebook**, and use the notebook editor's **Import Notebook** action to upload it.
3. In the editor, choose **Add Input** and attach [nabilsherif/oil-spill](https://www.kaggle.com/datasets/nabilsherif/oil-spill). Do not upload the synthetic fixture as the training dataset.
4. Enable **Internet** so Keras can download ImageNet ResNet50 weights and, if needed, install ReportLab for PDF generation. Kaggle may require account verification to enable Internet or accelerators.
5. Choose a current TensorFlow/Keras notebook image. The notebook requires **Keras 3** with the **TensorFlow** backend; its first cell prints the installed versions.

The notebook contains the training source, so cloning GitHub, adding GitHub credentials, or uploading a Kaggle API token is unnecessary.

## 2. Choose the compute mode

**GPU (recommended for the complete benchmark):** select an available GPU under the notebook's accelerator settings, then start the interactive session. This still depends on your GPU quota and Kaggle capacity. If allocation is queued, wait, try another offered accelerator, or switch to CPU. The code uses one TensorFlow-visible GPU; selecting two T4s does not enable distributed training automatically.

**CPU (no GPU allocation request):** select **Accelerator → None**. The notebook automatically sets `DEVICE = "cpu"` when no GPU is visible. This avoids requesting scarce GPU capacity, but Kaggle still controls general session availability. It is useful for checking setup; the full four-model benchmark is better run on a GPU.

The first cell exposes these settings:

```python
DEVICE = "cuda" if tf.config.list_physical_devices("GPU") else "cpu"
EPOCHS = 16
BATCH = 4
SIZE = 256
```

Keep **16 epochs, batch 4, size 256** to reproduce the repository's experimental protocol. A shorter run is a pipeline check, not a reproduction of the reported scores. If GPU memory is exhausted, reduce `BATCH` and use a fresh output folder; this changes the experiment configuration.

## 3. Run interactively

Use **Run All** from the notebook editor's Run menu, or execute the cells in order with **Shift+Enter**. Do **not** choose **Save & Run All** when your intention is to continue using the already allocated interactive session.

The cells will:

1. Check the environment and dataset mount. Both `/kaggle/input/oil-spill` and `/kaggle/input/datasets/nabilsherif/oil-spill` are supported.
2. Write the bundled Python modules under `/kaggle/working/sar-slick-lab`.
3. Audit the original labels and create the fixed 852/150 training/validation split.
4. Train U-Net CE, U-Net balanced, DeepLab CE, and DeepLab balanced. DeepLab downloads ImageNet ResNet50 weights on the first use.
5. Evaluate the validation-selected checkpoint for each experiment on the 110 held-out test images.
6. Display evidence, generate the PDF report, and create a downloadable results archive.

Watch the cell output for progress every 25 training batches and at every epoch. First-epoch tracing and weight downloads can take longer. `final/progress.json` estimates remaining time for the **current experiment**, not the full four-run suite. Previous T4 timings in the main README are historical measurements, not a guaranteed completion time.

## 4. Download results before ending the session

The final cell creates `/kaggle/working/sar-slick-lab-results.zip` and displays a download link. Download it through that link or Kaggle's working-directory file browser **before stopping the session**. It contains:

- `final/results.json`, dataset audits, previews, and progress;
- each experiment's `best.keras`, `latest.keras`, configuration, history, confusion matrix and prediction figures;
- `SAR_Slick_Lab_Report.pdf` and the exact Python source used for the run.

**Quick Save** saves the displayed notebook state without rerunning training; do not rely on it alone to preserve checkpoint files. Download the archive explicitly. **Save & Run All** creates a fresh batch session and can enter a queue or repeat training; it is optional for this interactive workflow.

## 5. Resume an interrupted run

Within the same live session, rerun the training cell. `latest.keras` restores completed epochs, optimizer state, and embedded history; an interrupted epoch is repeated. Keep the dataset, seed, image size, batch size, and learning rate unchanged. Increasing the total epoch budget is supported. A changed model/data configuration needs a new output directory.

After losing a session, restore a previously downloaded `final/` directory to `/kaggle/working/sar-slick-lab/final` **before** running the training cell. You can upload the downloaded ZIP as a private Kaggle input and extract it:

```python
from pathlib import Path
from zipfile import ZipFile

# Replace with the actual path shown under your attached private input.
saved_archive = Path("/kaggle/input/YOUR-SAVED-INPUT/sar-slick-lab-results.zip")
with ZipFile(saved_archive) as saved:
    saved.extractall(work)  # Use only the archive generated by your own trusted run.
assert (work / "final").is_dir()
```

Place this cell after the source-writing cells and before training. If the original and new sessions have incompatible TensorFlow/Keras versions, use a compatible image or start a fresh run.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| GPU session is queued | This is Kaggle capacity allocation. Use CPU or wait for an available accelerator; changing training code cannot bypass it. |
| A saved version is queued | Run in the editor's existing interactive session instead of starting Save & Run All. |
| Dataset assertion fails | Attach the exact oil-spill dataset and inspect `/kaggle/input`; update `dataset` if Kaggle gave the mount a different name. |
| Keras 3 error | Select a current TensorFlow/Keras image before running. Avoid mixing legacy `tf.keras`/Keras 2 with this project. |
| ResNet weight download fails | Enable Internet, then rerun. Scratch weights would change the experiment and are not a substitute for the full benchmark. |
| GPU memory error | Stop the failed process, reduce `BATCH`, and use a new output folder. |
| Configuration changed error | Restore the original settings to resume, or use a new `--out` directory. |
| Unknown training mask colors | Check dataset identity and annotation format. Training labels are intentionally validated strictly. |
| Undefined official test pixels | Already handled: void label 255 is excluded from loss/metrics and recorded in `test-audit.json`. |
| Session ended before download | Restore saved checkpoints if you downloaded them; unsaved working files may be lost. |

## Run the shipped inference app locally

Training is optional for trying the bundled, validation-selected U-Net checkpoint:

```bash
git clone https://github.com/Mohamxd777/sar-slick-lab.git
cd sar-slick-lab
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Open the local URL Streamlit prints, upload an unlabeled SAR image, and download its mask or overlay. Kaggle training does not expose this local Streamlit server as a public website.

## Sources

- [Kaggle notebook documentation](https://www.kaggle.com/docs/notebooks): interactive sessions, accelerator availability, notebook versions, and save modes.
- [Kaggle GPU usage guidance](https://www.kaggle.com/page/GPU-tips-and-tricks): quotas and avoiding duplicate runs.
