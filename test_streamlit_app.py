import importlib.util
from pathlib import Path

from streamlit.testing.v1 import AppTest


APP = Path(__file__).with_name("streamlit_app.py")


def load_helpers():
    spec = importlib.util.spec_from_file_location("sar_streamlit_app", APP)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except BaseException:
        pass
    return module


def test_empty_app_renders_without_exception():
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    assert not app.exception
    assert app.title[0].value == "SAR oil-spill segmentation study"
    assert not app.file_uploader
    assert len(app.tabs) == 4
    assert [tab.label for tab in app.tabs] == [
        "Methodology", "Model comparison", "Training curves", "Detailed results"
    ]
    assert "Data and experimental methodology" in [header.value for header in app.header]
    assert "Held-out benchmark" in [header.value for header in app.header]
    assert "Training curves and interpretation" in [header.value for header in app.header]
    comparison = next(frame.value for frame in app.dataframe if "Test mIoU (%)" in frame.value.columns)
    assert len(comparison) == 4
    assert comparison.loc[comparison["Experiment"] == "U-Net · Balanced", "Test mIoU (%)"].iloc[0] == 59.68


def test_methodology_includes_examiner_questions():
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    rendered = "\n".join(
        element.value for element in [*app.markdown, *app.caption, *app.info, *app.warning]
        if isinstance(element.value, str)
    )
    assert "look-alike resembles the oil-spill class" in rendered
    assert "Sea has the lowest weight (1.0)" in rendered
    assert "learning rate" in rendered.lower()
    settings = next(frame.value for frame in app.dataframe if "Reason" in frame.value.columns)
    assert settings.loc[settings["Item"] == "Learning rate", "Value"].iloc[0] == "0.001"


def test_benchmark_tables_match_checked_in_results():
    app_module = load_helpers()
    results = app_module.load_benchmark_results(str(app_module.RESULTS_PATH))
    comparison, iou, dice = app_module.experiment_tables(results)
    assert comparison["Experiment"].tolist() == list(app_module.EXPERIMENT_LABELS.values())
    assert iou["Class"].tolist() == list(app_module.NAMES)
    assert dice["Class"].tolist() == list(app_module.NAMES)
    winner = comparison.loc[comparison["Experiment"] == "U-Net · Balanced"].iloc[0]
    assert winner["Best epoch"] == 16
    assert winner["Test mIoU (%)"] == 59.68
    assert iou.loc[iou["Class"] == "Ship", "U-Net · Balanced"].iloc[0] == 31.08


def test_full_presentation_opens_and_navigates():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    open_button = next(button for button in app.button if button.label == "Open presentation")
    open_button.click().run()
    assert not app.exception
    assert any(header.value == "SAR Oil-Spill Segmentation — Presentation" for header in app.header)
    assert app.selectbox[0].value == "1 · Project overview"
    next_button = next(button for button in app.button if button.label == "Next")
    next_button.click().run()
    assert app.selectbox[0].value == "2 · Problem and classes"
    assert any(title.value == "Problem and output classes" for title in app.title)
