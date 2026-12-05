"""Streamlit inference app for the trained SAR slick segmentation model."""
from __future__ import annotations

import io
import os
from pathlib import Path

os.environ["KERAS_BACKEND"] = "tensorflow"

import keras
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import metrics  # noqa: F401 - registers the serializable training loss
import models  # noqa: F401 - registers the serializable preprocessing layer
from data_io import COLORS, MEAN, NAMES, STD


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("SAR_MODEL_PATH", APP_DIR / "model" / "best.keras"))
MODEL_SIZE = 256


def prepare_image(image: Image.Image, size: int = MODEL_SIZE) -> np.ndarray:
    """Convert an uploaded image into the model's standardized NHWC input."""
    rgb = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(rgb, dtype=np.float32) / 255.0
    return ((array - MEAN) / STD)[None, ...]


def colorize(mask: np.ndarray) -> Image.Image:
    """Map class IDs to the benchmark palette."""
    return Image.fromarray(COLORS[np.asarray(mask, dtype=np.uint8)])


def blend(image: Image.Image, mask_image: Image.Image, opacity: float) -> Image.Image:
    """Blend a color mask over its source image."""
    source = image.convert("RGB").resize(mask_image.size, Image.Resampling.BILINEAR)
    return Image.blend(source, mask_image, opacity)


def image_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@st.cache_resource(show_spinner=False, max_entries=2)
def load_segmentation_model(path: str, revision: int):
    return keras.models.load_model(path, compile=False)


@st.cache_data(show_spinner=False, max_entries=8)
def predict_mask(image_data: bytes, path: str, revision: int) -> np.ndarray:
    """Reuse inference when only display settings change; invalidate replaced weights."""
    with Image.open(io.BytesIO(image_data)) as image:
        tensor = prepare_image(image)
    model = load_segmentation_model(path, revision)
    logits = np.asarray(model(tensor, training=False))
    if logits.shape != (1, MODEL_SIZE, MODEL_SIZE, len(NAMES)) or not np.isfinite(logits).all():
        raise ValueError("The checkpoint did not produce finite 256 x 256 five-class logits.")
    return logits[0].argmax(axis=-1).astype(np.uint8)


st.set_page_config(
    page_title="SAR slick detector",
    page_icon=":material/satellite_alt:",
    layout="wide",
)

st.title("SAR slick detector", icon=":material/satellite_alt:")
st.markdown(
    "Upload a satellite SAR tile to segment **sea, oil spill, look-alike, ship, and land** "
    "with the validation-selected balanced U-Net."
)

with st.sidebar:
    st.header("Display settings", icon=":material/tune:")
    opacity = st.slider("Overlay opacity", 0.0, 1.0, 0.55, 0.05)
    st.caption("Model: balanced U-Net · 256 × 256 · five classes")
    st.caption("Official held-out test mIoU: 59.68%")

uploader = st.file_uploader(
    "Upload a SAR image",
    type=("png", "jpg", "jpeg", "tif", "tiff", "bmp"),
    help="Use an unlabelled RGB or grayscale SAR image. The model resizes it to 256 × 256.",
)

if uploader is None:
    with st.container(border=True):
        st.subheader("Ready for an image", icon=":material/upload_file:")
        st.write("Choose a SAR tile above to generate a segmentation mask.")
    st.stop()

try:
    source_image = Image.open(uploader).convert("RGB")
except Exception as error:
    st.error(f"The uploaded file could not be opened as an image: {error}", icon=":material/error:")
    st.stop()

if not MODEL_PATH.is_file():
    st.error(
        "The trained checkpoint is not available in this deployment. "
        "Add `model/best.keras` or set `SAR_MODEL_PATH`.",
        icon=":material/model_training:",
    )
    st.stop()

result_slot = st.container()
with result_slot.skeleton(height=430):
    try:
        prediction = predict_mask(image_bytes(source_image), str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    except Exception as error:
        st.error(f"The model could not process this image: {error}", icon=":material/error:")
        st.stop()
    mask_image = colorize(prediction)
    overlay_image = blend(source_image, mask_image, opacity)

left, middle, right = st.columns(3)
with left.container(border=True, height="stretch"):
    st.subheader("Input")
    st.image(source_image, width="stretch", alt="Uploaded SAR satellite tile")
with middle.container(border=True, height="stretch"):
    st.subheader("Segmentation")
    st.image(mask_image, width="stretch", alt="Five-class predicted segmentation mask")
with right.container(border=True, height="stretch"):
    st.subheader("Overlay")
    st.image(overlay_image, width="stretch", alt="Predicted segmentation colors over the SAR tile")

counts = np.bincount(prediction.ravel(), minlength=len(NAMES))
percentages = counts / counts.sum() * 100.0
summary = pd.DataFrame(
    {
        "Class": NAMES,
        "Pixels": counts,
        "Coverage (%)": np.round(percentages, 2),
        "Color": [f"rgb({r}, {g}, {b})" for r, g, b in COLORS],
    }
)

st.subheader("Predicted coverage", icon=":material/analytics:")
metrics_row = st.columns(4)
metrics_row[0].metric("Oil spill", f"{percentages[1]:.2f}%")
metrics_row[1].metric("Look-alike", f"{percentages[2]:.2f}%")
metrics_row[2].metric("Ship", f"{percentages[3]:.2f}%")
metrics_row[3].metric("Land", f"{percentages[4]:.2f}%")

table_col, chart_col = st.columns(2)
with table_col:
    st.dataframe(
        summary,
        hide_index=True,
        column_config={"Color": st.column_config.TextColumn("Palette")},
        key="coverage_table",
    )
with chart_col:
    st.bar_chart(
        summary,
        x="Class",
        y="Coverage (%)",
        color="Class",
        alt="Predicted image coverage percentage for each segmentation class",
    )

with st.container(horizontal=True):
    st.download_button(
        "Download mask",
        data=image_bytes(mask_image),
        file_name=f"{Path(uploader.name).stem}_segmentation.png",
        mime="image/png",
        icon=":material/download:",
        type="primary",
    )
    st.download_button(
        "Download overlay",
        data=image_bytes(overlay_image),
        file_name=f"{Path(uploader.name).stem}_overlay.png",
        mime="image/png",
        icon=":material/download:",
    )

st.caption(
    "Research model, not an operational spill alert. Dark radar returns can have causes other than oil, "
    "and ship segmentation remains the weakest class in the held-out evaluation."
)
