"""Package the source as a self-contained Kaggle notebook."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODULES = ("data_io.py", "models.py", "metrics.py", "run.py", "report.py")


def cell(kind, source):
    item = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        item.update(execution_count=None, outputs=[])
    return item


def main():
    cells = [
        cell("markdown", "# SAR Slick Lab\nFive-class oil-spill segmentation with U-Net and DeepLabV3+.\n"
             "Run this notebook interactively with **Run All** in the editor; do not start a separate Save & Run All job. "
             "GPU allocation can still queue when Kaggle is busy. CPU mode is available below but is much slower. "
             "Attach the `nabilsherif/oil-spill` dataset. Enable internet to fetch "
             "the Keras ResNet50 ImageNet weights. The cells below write the exact same modules as the local repo. "
             "The final run opens the official test split only after all four validation-selected models are trained."),
        cell("code", """import os
import sys
from pathlib import Path

os.environ["KERAS_BACKEND"] = "tensorflow"
import tensorflow as tf
import keras
if int(keras.__version__.split(".")[0]) < 3:
    raise RuntimeError("This project needs Keras 3. Select a current TensorFlow/Keras Kaggle image.")
# Edit these before running. CPU mode avoids requesting a GPU allocation.
DEVICE = "cuda" if tf.config.list_physical_devices("GPU") else "cpu"
EPOCHS = 16
BATCH = 4
SIZE = 256
work = Path("/kaggle/working/sar-slick-lab")
work.mkdir(parents=True, exist_ok=True)
os.chdir(work)
dataset = Path("/kaggle/input/oil-spill")
if not dataset.is_dir():
    dataset = Path("/kaggle/input/datasets/nabilsherif/oil-spill")
assert dataset.is_dir(), "Attach the nabilsherif/oil-spill dataset before running."
print("TensorFlow", tf.__version__, "Keras", keras.__version__)
print("Device:", DEVICE, "Dataset:", dataset)
if DEVICE == "cpu":
    print("CPU selected: full training is much slower. GPU availability is controlled by Kaggle.")"""),
    ]
    for name in MODULES:
        cells.append(cell("code", f"%%writefile {name}\n" + (ROOT / name).read_text(encoding="utf-8-sig")))
    cells.extend([
        cell("markdown", "## Train all four configurations and compare their held-out predictions"),
        cell("code", """import subprocess
subprocess.run([sys.executable, "run.py", "--data", str(dataset), "--out", "final",
                "--device", DEVICE, "--epochs", str(EPOCHS), "--size", str(SIZE), "--batch", str(BATCH)], check=True)"""),
        cell("markdown", "## View results and save the report\nThe report and evidence files appear under the notebook output directory."),
        cell("code", """import importlib.util
import json
from IPython.display import Image, display

if importlib.util.find_spec("reportlab") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "reportlab>=4,<6"], check=True)
results = json.loads(Path("final/results.json").read_text())
print(json.dumps(results, indent=2))
display(Image(filename="final/dataset-preview.png"))
for row in results["experiments"]:
    print(row["experiment"])
    for filename in ["history.png", "confusion.png", "predictions.png"]:
        display(Image(filename=str(Path("final") / row["experiment"] / filename)))
subprocess.run([sys.executable, "report.py", "--run", "final",
                "--pdf", "SAR_Slick_Lab_Report.pdf"], check=True)"""),
        cell("markdown", "## Download before ending the session\n"
             "The archive contains all four models, optimizer checkpoints, metrics, plots, and the report. "
             "Download it now. Quick Save alone does not guarantee that working-directory files are preserved. "
             "A separate Save & Run All job is optional and retrains from a clean session."),
        cell("code", """import shutil
from IPython.display import FileLink
archive = shutil.make_archive("/kaggle/working/sar-slick-lab-results", "zip", root_dir=work)
display(FileLink(archive))"""),
    ])
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3",
                "language": "python", "name": "python3"}, "accelerator": "GPU"},
                "nbformat": 4, "nbformat_minor": 4}
    (ROOT / "SAR_Slick_Lab.ipynb").write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
