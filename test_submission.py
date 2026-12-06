import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def test_official_submission_evidence_is_complete():
    results = json.loads((ROOT / "artifacts/final/results.json").read_text(encoding="utf-8"))
    assert results["synthetic"] is False
    assert results["test_images"] == 110
    assert len(results["experiments"]) == 4
    assert {row["experiment"] for row in results["experiments"]} == {
        "unet-ce", "unet-balanced", "deeplab-ce", "deeplab-balanced"
    }
    for row in results["experiments"]:
        assert len(row["iou"]) == len(row["dice"]) == 5
        assert len(row["confusion"]) == 5
        folder = ROOT / "artifacts/final" / row["experiment"]
        for name in ("history.png", "confusion.png", "predictions.png"):
            assert (folder / name).stat().st_size > 10_000


def test_deliverables_are_final_not_smoke_placeholders():
    report = ROOT / "SAR_Slick_Lab_Report.pdf"
    notebook = ROOT / "SAR_Keras_Evaluation.ipynb"
    assert report.stat().st_size > 1_000_000
    data = json.loads(notebook.read_text(encoding="utf-8"))
    assert sum(len(cell.get("outputs", [])) for cell in data["cells"]) >= 20
    assert (ROOT / "model/best.keras").stat().st_size > 10_000_000
