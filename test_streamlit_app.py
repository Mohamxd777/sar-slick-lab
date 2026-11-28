import importlib.util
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
