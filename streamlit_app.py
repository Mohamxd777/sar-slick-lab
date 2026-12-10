"""Streamlit inference app for the trained SAR slick segmentation model."""
from __future__ import annotations

import io
import json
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
RESULTS_PATH = APP_DIR / "artifacts" / "final" / "results.json"
MODEL_SIZE = 256

EXPERIMENT_LABELS = {
    "unet-ce": "U-Net · Cross-entropy",
    "unet-balanced": "U-Net · Balanced",
    "deeplab-ce": "DeepLabV3+ · Cross-entropy",
    "deeplab-balanced": "DeepLabV3+ · Balanced",
}

PRESENTATION_SLIDES = (
    "1 · Project overview",
    "2 · Problem and classes",
    "3 · Dataset and preprocessing",
    "4 · U-Net architecture",
    "5 · DeepLabV3+ architecture",
    "6 · Losses and class imbalance",
    "7 · Training and model selection",
    "8 · Four-model comparison",
    "9 · Five-class results",
    "10 · Deployment and inference",
    "11 · Limitations and conclusion",
)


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


@st.cache_data(show_spinner=False)
def load_benchmark_results(path: str) -> dict:
    """Load the checked-in held-out benchmark used by the report and app."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def experiment_tables(results: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return experiment, per-class IoU, and per-class Dice tables."""
    experiments = results["experiments"]
    comparison = pd.DataFrame(
        {
            "Experiment": [EXPERIMENT_LABELS[row["experiment"]] for row in experiments],
            "Best epoch": [row["best_epoch"] for row in experiments],
            "Validation mIoU (%)": [100 * row["val_miou"] for row in experiments],
            "Test mIoU (%)": [100 * row["miou"] for row in experiments],
            "Pixel accuracy (%)": [100 * row["accuracy"] for row in experiments],
            "Training time (min)": [row["seconds"] / 60 for row in experiments],
        }
    ).round(2)
    iou = pd.DataFrame(
        {EXPERIMENT_LABELS[row["experiment"]]: [100 * value if value is not None else np.nan for value in row["iou"]]
         for row in experiments},
        index=NAMES,
    ).rename_axis("Class").reset_index().round(2)
    dice = pd.DataFrame(
        {EXPERIMENT_LABELS[row["experiment"]]: [100 * value if value is not None else np.nan for value in row["dice"]]
         for row in experiments},
        index=NAMES,
    ).rename_axis("Class").reset_index().round(2)
    return comparison, iou, dice


def change_slide(offset: int) -> None:
    """Move the presentation selector while keeping it within the deck."""
    current = PRESENTATION_SLIDES.index(st.session_state.presentation_slide)
    st.session_state.presentation_slide = PRESENTATION_SLIDES[
        min(max(current + offset, 0), len(PRESENTATION_SLIDES) - 1)
    ]


def render_presentation(results, comparison, iou, dice, winner) -> None:
    """Render a self-contained technical presentation from benchmark evidence."""
    st.divider()
    st.header("SAR Oil-Spill Segmentation — Presentation", icon=":material/co_present:")
    st.caption("Use the selector or Previous/Next buttons. Every reported score comes from the held-out benchmark.")
    slide = st.selectbox("Slide", PRESENTATION_SLIDES, key="presentation_slide")
    slide_index = PRESENTATION_SLIDES.index(slide)
    st.progress((slide_index + 1) / len(PRESENTATION_SLIDES), text=f"Slide {slide_index + 1} of {len(PRESENTATION_SLIDES)}")

    with st.container(border=True):
        if slide_index == 0:
            st.title("Five-class SAR semantic segmentation")
            st.markdown("**Goal:** assign every image pixel to **sea, oil spill, look-alike, ship, or land**. The project compares U-Net and DeepLabV3+ in Keras and deploys the best checkpoint.")
            cards = st.columns(4)
            cards[0].metric("Architectures", "2")
            cards[1].metric("Experiments", "4")
            cards[2].metric("Training epochs", "16 each")
            cards[3].metric("Best test mIoU", f"{100 * winner['miou']:.2f}%")
            st.code("SAR image → preprocessing → Keras model → 5 logits per pixel → argmax mask", language="text")
            with st.expander("Speaker notes"):
                st.write("Open by defining semantic segmentation: unlike image classification, it predicts one class for every pixel.")

        elif slide_index == 1:
            st.title("Problem and output classes")
            class_table = pd.DataFrame({"ID": range(5), "Class": NAMES, "Mask RGB": [f"({r}, {g}, {b})" for r, g, b in COLORS]})
            st.dataframe(class_table, hide_index=True, width="stretch")
            st.markdown("Oil often appears dark in SAR imagery, but other ocean conditions can also appear dark. The **look-alike** class makes the task more difficult than simple dark-region detection.")
            st.code("Input  [batch, 256, 256, 3]\nOutput [batch, 256, 256, 5]", language="text")
            with st.expander("Speaker notes"):
                st.write("The five output values are logits. Argmax chooses the largest score at each pixel.")

        elif slide_index == 2:
            st.title("Dataset and preprocessing")
            flow = st.columns(3)
            flow[0].metric("Official train pairs", "1,002")
            flow[1].metric("Training split", "852")
            flow[2].metric("Validation split", "150")
            st.markdown("The split is deterministic with seed 42. Images use bilinear resizing; masks use nearest-neighbour resizing so class IDs are never blended. Training adds aligned flips and quarter-turn rotations.")
            st.code("x = image.astype(float32) / 255\nx = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]", language="python")
            st.info("Undefined test-mask colours become void label 255 and are excluded from loss and metrics; no class is guessed.", icon=":material/verified:")
            with st.expander("Speaker notes"):
                st.write("Nearest-neighbour is essential for masks because an interpolated class such as 1.5 has no meaning.")

        elif slide_index == 3:
            st.title("U-Net: preserve detail while learning context")
            st.code("Encoder: 256²×24 → 128²×48 → 64²×96 → 32²×192\nBottleneck: 16²×384\nDecoder: 32²×192 → 64²×96 → 128²×48 → 256²×24\nOutput: 256²×5 logits", language="text")
            st.markdown("Each stage uses two Conv–GroupNorm–ReLU blocks. The encoder learns increasingly abstract features; the decoder restores resolution. Four **skip connections** return high-resolution boundary information.")
            st.code("x = double_conv(x, width)\nskips.append(x)\nx = MaxPooling2D()(x)\n# decoder: resize + concatenate the matching skip", language="python")
            with st.expander("Speaker notes"):
                st.write("Group normalization suits batch size four because it is less dependent on batch statistics.")

        elif slide_index == 4:
            st.title("DeepLabV3+: pretrained and multi-scale")
            st.markdown("DeepLabV3+ uses an ImageNet-pretrained **ResNet50** encoder. It extracts a low-level feature map for boundaries and a stride-16 high-level map for semantics.")
            st.code("High feature → 1×1 branch\n             → dilation 3 branch\n             → dilation 6 branch\n             → dilation 9 branch\n             → global-pooling branch\nAll branches → concatenate → decoder + low feature → 5 logits", language="text")
            st.markdown("Dilated convolutions increase the receptive field without proportionally increasing parameters. The global-pooling branch supplies image-wide context.")
            with st.expander("Speaker notes"):
                st.write("ImageNet pretraining is useful initialization, but its natural-image domain differs from SAR, so it does not guarantee the best result.")

        elif slide_index == 5:
            st.title("Losses and class imbalance")
            st.latex(r"L_{balanced}=L_{weighted\ CE}+0.5(1-Dice)")
            st.latex(r"w_c=\min\left(8,\sqrt{\frac{n_{max}}{n_c}}\right)")
            st.markdown("Sea dominates the pixel count. Weighted cross-entropy increases the influence of rare classes, while Dice directly rewards overlap between predicted and true regions. Weights are computed from training masks only.")
            st.latex(r"IoU_c=\frac{TP_c}{TP_c+FP_c+FN_c}")
            st.markdown("mIoU averages class IoUs, so a strong sea score cannot completely hide weak ship or oil performance.")
            with st.expander("Speaker notes"):
                st.write("The square root and cap of eight prevent inverse-frequency weights from becoming extreme.")

        elif slide_index == 6:
            st.title("Training and fair model selection")
            training = pd.DataFrame({"Setting": ["Epochs", "Batch", "Resolution", "Learning rate", "Optimizer", "Weight decay", "Seed"], "Value": ["16", "4", "256 × 256", "0.001", "AdamW", "0.0001", "42"]})
            st.dataframe(training, hide_index=True, width="stretch")
            st.markdown("After every epoch, validation mIoU is measured. `best.keras` stores the checkpoint with the highest validation mIoU; `latest.keras` stores resumable model and optimizer state. The test set is opened only after selection.")
            st.code("train → validate → save best checkpoint → finish selection → evaluate held-out test", language="text")
            with st.expander("Speaker notes"):
                st.write("Validation chooses the checkpoint. The test split reports final performance and should not guide repeated tuning.")

        elif slide_index == 7:
            st.title("Comparison of all four experiments")
            st.dataframe(comparison, hide_index=True, width="stretch")
            st.bar_chart(comparison.set_index("Experiment")[["Validation mIoU (%)", "Test mIoU (%)"]], horizontal=True)
            gain = comparison.loc[1, "Test mIoU (%)"] - comparison.loc[0, "Test mIoU (%)"]
            st.success(f"Balanced U-Net ranked first at {100 * winner['miou']:.2f}% test mIoU. Balancing improved U-Net by {gain:.2f} percentage points.", icon=":material/trophy:")
            with st.expander("Speaker notes"):
                st.write("Do not claim U-Net is universally superior. Say it was best under this dataset, split and training budget.")

        elif slide_index == 8:
            st.title("Five-class results for the winning model")
            winning_iou = pd.DataFrame({"Class": NAMES, "IoU (%)": [100 * value for value in winner["iou"]]}).round(2)
            winning_dice = pd.DataFrame({"Class": NAMES, "Dice (%)": [100 * value for value in winner["dice"]]}).round(2)
            left, right = st.columns(2)
            left.dataframe(winning_iou, hide_index=True, width="stretch")
            right.dataframe(winning_dice, hide_index=True, width="stretch")
            st.bar_chart(winning_iou.set_index("Class"))
            st.markdown("**Sea** and **land** are strongest because they occupy larger, more consistent regions. Oil and look-alike are visually similar. **Ship** is weakest because it occupies very few pixels and can shrink during resizing.")
            with st.expander("Speaker notes"):
                st.write("Pixel accuracy is 93.77%, but mIoU is 59.68% because accuracy is dominated by abundant sea pixels.")

        elif slide_index == 9:
            st.title("Deployment and inference")
            st.code("Upload image → RGB conversion → resize → normalize → U-Net forward pass\n→ validate [1,256,256,5] finite logits → argmax → mask + overlay + coverage", language="text")
            st.markdown("The Streamlit app loads the validation-selected balanced U-Net. `st.cache_resource` avoids repeatedly loading the model; `st.cache_data` avoids repeating inference when only overlay opacity changes.")
            st.markdown("The interface provides the predicted mask, visual overlay, class coverage table and downloadable PNG files. Coverage is a pixel percentage, not calibrated probability or physical area.")
            with st.expander("Speaker notes"):
                st.write("The deployed app performs inference only. Training happened separately on Kaggle.")

        else:
            st.title("Limitations and conclusion")
            st.markdown("- One random tile-level split and one seed do not measure statistical uncertainty.\n- Related tiles could cause scene leakage; scene-level splitting would be stronger.\n- Resizing to 256 × 256 can remove small ships and fine boundaries.\n- ImageNet pretraining is not SAR-specific.\n- The system is a research prototype, not an operational spill alert.")
            st.success("Conclusion: balanced U-Net delivered the best held-out performance at 59.68% mIoU and was selected for deployment.", icon=":material/check_circle:")
            st.markdown("**Next steps:** scene-level cross-validation, higher-resolution overlapping tiles, rare-class sampling, focal/Tversky losses, SAR-specific pretraining, uncertainty calibration, and multi-sensor evaluation.")
            with st.expander("Speaker notes"):
                st.write("Finish by separating the demonstrated result from future work: the benchmark proves performance only on this held-out dataset.")

    navigation = st.columns([1, 1, 4, 1])
    navigation[0].button("Previous", icon=":material/arrow_back:", disabled=slide_index == 0, on_click=change_slide, args=(-1,), use_container_width=True)
    navigation[1].button("Next", icon=":material/arrow_forward:", disabled=slide_index == len(PRESENTATION_SLIDES) - 1, on_click=change_slide, args=(1,), use_container_width=True)
    if navigation[3].button("Close", icon=":material/close:", use_container_width=True):
        st.session_state.presentation_open = False
        st.rerun()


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

try:
    benchmark = load_benchmark_results(str(RESULTS_PATH))
    comparison_table, iou_table, dice_table = experiment_tables(benchmark)
    winning_row = max(benchmark["experiments"], key=lambda row: row["miou"])
except (OSError, KeyError, ValueError, json.JSONDecodeError) as error:
    benchmark = None
    st.warning(f"Benchmark results could not be loaded: {error}", icon=":material/warning:")

with st.sidebar:
    st.header("Display settings", icon=":material/tune:")
    opacity = st.slider("Overlay opacity", 0.0, 1.0, 0.55, 0.05)
    st.caption("Model: balanced U-Net · 256 × 256 · five classes")
    st.caption("Official held-out test mIoU: 59.68%")

prediction_tab, benchmark_tab, details_tab = st.tabs(
    ["Try the model", "Model comparison", "Detailed results"]
)

with prediction_tab:
    uploader = st.file_uploader(
        "Upload a SAR image",
        type=("png", "jpg", "jpeg", "tif", "tiff", "bmp"),
        help="Use an unlabelled RGB or grayscale SAR image. The model resizes it to 256 × 256.",
    )

    if uploader is None:
        with st.container(border=True):
            st.subheader("Ready for an image", icon=":material/upload_file:")
            st.write("Choose a SAR tile above to generate a segmentation mask.")
    else:
        try:
            source_image = Image.open(uploader).convert("RGB")
        except Exception as error:
            st.error(f"The uploaded file could not be opened as an image: {error}", icon=":material/error:")
        else:
            if not MODEL_PATH.is_file():
                st.error(
                    "The trained checkpoint is not available in this deployment. "
                    "Add `model/best.keras` or set `SAR_MODEL_PATH`.",
                    icon=":material/model_training:",
                )
            else:
                result_slot = st.container()
                with result_slot.skeleton(height=430):
                    try:
                        prediction = predict_mask(
                            image_bytes(source_image), str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns
                        )
                    except Exception as error:
                        st.error(f"The model could not process this image: {error}", icon=":material/error:")
                        prediction = None

                if prediction is not None:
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
                    summary = pd.DataFrame({
                        "Class": NAMES,
                        "Pixels": counts,
                        "Coverage (%)": np.round(percentages, 2),
                        "Color": [f"rgb({r}, {g}, {b})" for r, g, b in COLORS],
                    })
                    st.subheader("Predicted coverage", icon=":material/analytics:")
                    metrics_row = st.columns(4)
                    for column, index in zip(metrics_row, range(1, 5)):
                        column.metric(NAMES[index], f"{percentages[index]:.2f}%")

                    table_col, chart_col = st.columns(2)
                    with table_col:
                        st.dataframe(
                            summary,
                            hide_index=True,
                            column_config={"Color": st.column_config.TextColumn("Palette")},
                            key="coverage_table",
                        )
                    with chart_col:
                        st.bar_chart(summary, x="Class", y="Coverage (%)", color="Class")

                    with st.container(horizontal=True):
                        st.download_button(
                            "Download mask", image_bytes(mask_image),
                            f"{Path(uploader.name).stem}_segmentation.png", "image/png",
                            icon=":material/download:", type="primary",
                        )
                        st.download_button(
                            "Download overlay", image_bytes(overlay_image),
                            f"{Path(uploader.name).stem}_overlay.png", "image/png",
                            icon=":material/download:",
                        )

with benchmark_tab:
    st.header("Held-out benchmark", icon=":material/leaderboard:")
    if benchmark is not None:
        top = st.columns(4)
        top[0].metric("Best model", EXPERIMENT_LABELS[winning_row["experiment"]])
        top[1].metric("Best test mIoU", f"{100 * winning_row['miou']:.2f}%")
        top[2].metric("Pixel accuracy", f"{100 * winning_row['accuracy']:.2f}%")
        top[3].metric("Test images", str(benchmark["test_images"]))
        st.dataframe(
            comparison_table,
            hide_index=True,
            width="stretch",
            key="experiment_comparison",
        )
        chart_data = comparison_table.set_index("Experiment")[["Validation mIoU (%)", "Test mIoU (%)"]]
        st.bar_chart(chart_data, horizontal=True)
        st.success(
            "Balanced U-Net ranked first. Balancing improved U-Net by "
            f"{comparison_table.loc[1, 'Test mIoU (%)'] - comparison_table.loc[0, 'Test mIoU (%)']:.2f} "
            "percentage points on the held-out test set.",
            icon=":material/trophy:",
        )
        st.caption(
            "All checkpoints were selected by validation mIoU before final test evaluation. "
            "The displayed training times cover each 16-epoch experiment."
        )

with details_tab:
    st.header("Per-class performance", icon=":material/analytics:")
    if benchmark is not None:
        st.subheader("Intersection over Union (%)")
        st.dataframe(iou_table, hide_index=True, width="stretch", key="class_iou")
        st.bar_chart(iou_table.set_index("Class")[EXPERIMENT_LABELS["unet-balanced"]])
        st.subheader("Dice score (%)")
        st.dataframe(dice_table, hide_index=True, width="stretch", key="class_dice")

        class_cards = st.columns(5)
        for column, name, value in zip(class_cards, NAMES, winning_row["iou"]):
            column.metric(name, f"{100 * value:.2f}% IoU")

        st.subheader("Confusion matrices")
        st.caption("Rows are true classes; columns are predicted classes. Values are held-out pixel counts.")
        for row in benchmark["experiments"]:
            with st.expander(EXPERIMENT_LABELS[row["experiment"]]):
                matrix = pd.DataFrame(row["confusion"], index=NAMES, columns=NAMES)
                st.dataframe(matrix, width="stretch")
                st.caption(f"Ignored void pixels after resizing: {row['ignored_pixels']}")

        st.info(
            "Sea and land are the strongest classes. Oil spill and look-alike remain difficult to separate, "
            "and ship is the weakest class because it occupies very few pixels and is sensitive to resizing.",
            icon=":material/info:",
        )

st.caption(
    "Research model, not an operational spill alert. Dark radar returns can have causes other than oil, "
    "and ship segmentation remains the weakest class in the held-out evaluation."
)

st.divider()
presentation_callout, presentation_action = st.columns([4, 1])
with presentation_callout:
    st.subheader("Present the complete project", icon=":material/slideshow:")
    st.write("Open an 11-slide technical presentation with evidence, equations, code flow, results, and speaker notes.")
with presentation_action:
    if st.button(
        "Open presentation",
        icon=":material/co_present:",
        type="primary",
        use_container_width=True,
    ):
        st.session_state.presentation_open = True

if st.session_state.get("presentation_open", False):
    if benchmark is None:
        st.error("The presentation needs the bundled benchmark results.", icon=":material/error:")
    else:
        st.session_state.setdefault("presentation_slide", PRESENTATION_SLIDES[0])
        render_presentation(benchmark, comparison_table, iou_table, dice_table, winning_row)
