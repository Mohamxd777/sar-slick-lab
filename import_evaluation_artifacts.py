"""Extract the official Kaggle evaluation evidence from an executed notebook."""
import argparse
import base64
import json
from pathlib import Path


EXPERIMENTS = ("unet-ce", "unet-balanced", "deeplab-ce", "deeplab-balanced")
FIGURES = ("history.png", "confusion.png", "predictions.png")


def extract(notebook_path: Path, output_dir: Path) -> None:
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    final_outputs = code_cells[-1].get("outputs", [])
    stream_text = "".join(
        "".join(output.get("text", []))
        for output in final_outputs
        if output.get("output_type") == "stream"
    )
    marker = stream_text.find('{\n  "synthetic"')
    if marker < 0:
        raise ValueError("Official results JSON was not found in the final cell output")
    results, _ = json.JSONDecoder().raw_decode(stream_text[marker:])
    if results.get("synthetic") or len(results.get("experiments", [])) != 4:
        raise ValueError("Notebook does not contain the four-run official benchmark")

    images = [
        output["data"]["image/png"]
        for output in final_outputs
        if output.get("output_type") == "display_data" and "image/png" in output.get("data", {})
    ]
    if len(images) != 13:
        raise ValueError(f"Expected 13 official figures, found {len(images)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "dataset-preview.png").write_bytes(base64.b64decode(images[0]))
    cursor = 1
    for experiment in EXPERIMENTS:
        folder = output_dir / experiment
        folder.mkdir(exist_ok=True)
        for filename in FIGURES:
            (folder / filename).write_bytes(base64.b64decode(images[cursor]))
            cursor += 1

    provenance = {
        "source_notebook": notebook_path.name,
        "source": "Kaggle saved evaluation run 375034196",
        "evaluation_url": "https://www.kaggle.com/code/mohamedezzat777/sar-keras-evaluation/output",
        "training_url": "https://www.kaggle.com/code/mohamedezzat777/sar-slick-lab",
        "training_seconds": 3006.3,
        "evaluation_seconds": 349.6,
        "official_train_tiles": 1002,
        "train_tiles": 852,
        "validation_tiles": 150,
        "test_tiles": 110,
        "seed": 42,
        "epochs": 16,
        "image_size": [256, 256],
        "batch_size": 4,
        "test_unknown_pixels_original": 337,
        "test_unknown_pixels_resized": 22,
    }
    (output_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--out", type=Path, default=Path("artifacts/final"))
    args = parser.parse_args()
    extract(args.notebook, args.out)
