import importlib.util
import io
from pathlib import Path

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest


APP = Path(__file__).with_name("streamlit_app.py")


def load_helpers():
    spec = importlib.util.spec_from_file_location("sar_streamlit_app", APP)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except BaseException:
        # st.stop() is expected when the module is imported without an upload.
        pass
    return module


def test_image_preprocessing_and_palette():
    app = load_helpers()
    image = Image.new("L", (32, 20), 127)
    tensor = app.prepare_image(image)
    assert tensor.shape == (1, 256, 256, 3)
    assert tensor.dtype == np.float32

    mask = np.arange(5, dtype=np.uint8)[None, :]
    colored = np.asarray(app.colorize(mask))
    np.testing.assert_array_equal(colored[0], app.COLORS)


def test_empty_app_renders_without_exception():
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    assert not app.exception
    assert app.title[0].value == "SAR slick detector"
    assert app.file_uploader
    assert "Ready for an image" in app.subheader[0].value
    assert len(app.tabs) == 3
    assert "Held-out benchmark" in [header.value for header in app.header]
    comparison = next(frame.value for frame in app.dataframe if "Test mIoU (%)" in frame.value.columns)
    assert len(comparison) == 4
    assert comparison.loc[comparison["Experiment"] == "U-Net · Balanced", "Test mIoU (%)"].iloc[0] == 59.68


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


def test_real_checkpoint_upload_and_overlay_rerun():
    """Exercise the shipped weights, coverage table, downloads and display rerun."""
    buffer = io.BytesIO()
    Image.new("L", (48, 32), 110).save(buffer, format="PNG")
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    app.file_uploader[0].upload("sar.png", buffer.getvalue(), "image/png").run()
    assert not app.exception
    assert not app.error
    summary = app.dataframe[0].value
    assert summary["Pixels"].sum() == 256 * 256
    assert abs(summary["Coverage (%)"].sum() - 100) < .03
    assert len(app.get("download_button")) == 2
    app.slider[0].set_value(.75).run()
    assert not app.exception
    np.testing.assert_array_equal(app.dataframe[0].value["Pixels"], summary["Pixels"])


def test_invalid_image_shows_actionable_error():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.file_uploader[0].upload("broken.png", b"not a PNG", "image/png").run()
    assert not app.exception
    assert "could not be opened" in app.error[0].value
