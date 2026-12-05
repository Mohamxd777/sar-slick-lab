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
