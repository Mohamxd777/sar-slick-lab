"""Streamlit inference app for the trained SAR slick segmentation model."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from data_io import COLORS, NAMES


APP_DIR = Path(__file__).resolve().parent
RESULTS_PATH = APP_DIR / "artifacts" / "final" / "results.json"

EXPERIMENT_LABELS = {
    "unet-ce": "U-Net · Cross-entropy",
    "unet-balanced": "U-Net · Balanced",
    "deeplab-ce": "DeepLabV3+ · Cross-entropy",
    "deeplab-balanced": "DeepLabV3+ · Balanced",
}
HISTORY_PATHS = {
    key: APP_DIR / "artifacts" / "final" / key / "history.png"
    for key in EXPERIMENT_LABELS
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


st.set_page_config(
    page_title="SAR slick detector",
    page_icon=":material/satellite_alt:",
    layout="wide",
)

st.title("SAR oil-spill segmentation study", icon=":material/satellite_alt:")
st.markdown(
    "Complete methodology and held-out results for the Keras comparison of **U-Net** and **DeepLabV3+** "
    "across five SAR segmentation classes."
)

try:
    benchmark = load_benchmark_results(str(RESULTS_PATH))
    comparison_table, iou_table, dice_table = experiment_tables(benchmark)
    winning_row = max(benchmark["experiments"], key=lambda row: row["miou"])
except (OSError, KeyError, ValueError, json.JSONDecodeError) as error:
    benchmark = None
    st.warning(f"Benchmark results could not be loaded: {error}", icon=":material/warning:")

with st.sidebar:
    st.header("Study summary", icon=":material/summarize:")
    st.caption("Model: balanced U-Net · 256 × 256 · five classes")
    st.caption("Learning rate: 0.001 · batch size: 4 · 16 epochs")
    st.caption("Official held-out test mIoU: 59.68%")

methodology_tab, benchmark_tab, training_tab, details_tab, viva_tab = st.tabs(
    ["Methodology", "Model comparison", "Training curves", "Detailed results", "Quick viva answers"]
)

with methodology_tab:
    st.header("Data and experimental methodology", icon=":material/science:")
    headline = st.columns(5)
    headline[0].metric("Classes", "5")
    headline[1].metric("Train", "852")
    headline[2].metric("Validation", "150")
    headline[3].metric("Test", "110")
    headline[4].metric("Learning rate", "0.001")

    st.subheader("Classes and the look-alike problem")
    class_table = pd.DataFrame({
        "ID": range(5),
        "Class": NAMES,
        "Mask RGB": [f"({r}, {g}, {b})" for r, g, b in COLORS],
    })
    st.dataframe(class_table, hide_index=True, width="stretch", key="method_classes")
    st.info(
        "A look-alike resembles the oil-spill class in SAR imagery because both may appear dark. "
        "It is not confirmed oil and may arise from natural films, low wind, rain effects, or ocean-current boundaries; "
        "the dataset does not identify the physical cause of every look-alike.",
        icon=":material/waves:",
    )

    preprocessing, alignment = st.columns(2)
    with preprocessing.container(border=True):
        st.subheader("Preprocessing and normalization")
        st.markdown(
            "1. Convert every image to RGB.\n"
            "2. Decode exact mask colours into IDs 0–4.\n"
            "3. Resize images to 256 × 256 with bilinear interpolation.\n"
            "4. Resize masks with nearest neighbour to preserve class IDs.\n"
            "5. Divide pixels by 255, then apply ImageNet channel normalization.\n"
            "6. During training, apply aligned horizontal flips and 0/90/180/270° rotations."
        )
        st.code(
            "x = image.astype(np.float32) / 255\n"
            "x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]",
            language="python",
        )
    with alignment.container(border=True):
        st.subheader("Image–mask alignment checks")
        st.markdown(
            "- Pair files by the same case-insensitive filename stem (`img_0001` with `img_0001`).\n"
            "- Reject duplicate stems.\n"
            "- Reject missing image or mask partners.\n"
            "- Reject image–mask dimension differences.\n"
            "- Apply every augmentation identically to the image and mask.\n"
            "- Reject unknown colours in training/validation; test void pixels use ID 255 and are ignored."
        )
        st.code("if images.keys() != masks.keys(): raise ValueError\nif source.size != mask.size: raise ValueError", language="python")

    st.subheader("Split, training and loss")
    settings = pd.DataFrame({
        "Item": ["Official train pairs", "Split", "Seed", "Epochs", "Batch size", "Learning rate", "Optimizer", "Weight decay", "Selection metric"],
        "Value": ["1,002", "852 train / 150 validation (85/15)", "42", "16", "4", "0.001", "AdamW", "0.0001", "Validation mIoU"],
        "Reason": [
            "Provided training collection", "Reproducible held-out validation", "Repeatable split and shuffling",
            "Fixed equal compute budget across four experiments", "Fits both models in GPU memory",
            "Shared controlled setting", "Adaptive optimization with decoupled weight decay",
            "Regularization", "Appropriate for imbalanced segmentation",
        ],
    })
    st.dataframe(settings, hide_index=True, width="stretch", key="training_settings")
    st.warning(
        "Sixteen epochs and batch size four were controlled practical choices, not proven global optima. "
        "A stronger follow-up would use a larger maximum epoch count with early stopping and learning-rate reduction.",
        icon=":material/experiment:",
    )

    weights = pd.DataFrame({
        "Class": NAMES,
        "Weight": [1.0, 8.0, 3.9471, 8.0, 4.0888],
        "Interpretation": ["Lowest: dominant class", "Highest: capped rare class", "Moderate", "Highest: capped rare class", "Moderate"],
    })
    loss_col, model_col = st.columns(2)
    with loss_col:
        st.subheader("Weighting and loss")
        st.dataframe(weights, hide_index=True, width="stretch", key="class_weights")
        st.latex(r"w_c=\min\left(8,\sqrt{n_{max}/n_c}\right)")
        st.latex(r"L_{balanced}=L_{weighted\ sparse\ CE}+0.5(1-Dice)")
        st.caption("Sea has the lowest weight (1.0). Oil spill and ship have the highest capped weight (8.0).")
    with model_col:
        st.subheader("Architectures")
        st.markdown(
            "**U-Net:** trained from scratch; four encoder/decoder levels, skip connections and GroupNorm.\n\n"
            "**DeepLabV3+:** ImageNet-pretrained ResNet50 encoder with new ASPP and decoder layers. "
            "The entire encoder was trainable from epoch one, so it was fine-tuned end-to-end.\n\n"
            "**Target format:** integer mask IDs, so training used sparse softmax cross-entropy from logits, "
            "not one-hot categorical targets."
        )

with benchmark_tab:
    st.header("Held-out benchmark", icon=":material/leaderboard:")
    if benchmark is not None:
        top = st.columns(5)
        top[0].metric("Best model", EXPERIMENT_LABELS[winning_row["experiment"]])
        top[1].metric("Best test mIoU", f"{100 * winning_row['miou']:.2f}%")
        top[2].metric("Winner accuracy", f"{100 * winning_row['accuracy']:.2f}%")
        highest_accuracy = max(benchmark["experiments"], key=lambda row: row["accuracy"])
        top[3].metric("Highest raw accuracy", f"{100 * highest_accuracy['accuracy']:.2f}%")
        top[4].metric("Test images", str(benchmark["test_images"]))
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
        st.info(
            "U-Net Cross-entropy has the highest raw pixel accuracy (95.92%), but balanced U-Net has the best "
            "mIoU (59.68%). mIoU is the primary metric because raw accuracy is dominated by abundant sea pixels.",
            icon=":material/info:",
        )
        st.caption(
            "All checkpoints were selected by validation mIoU before final test evaluation. "
            "The displayed training times cover each 16-epoch experiment."
        )

with training_tab:
    st.header("Training curves and interpretation", icon=":material/show_chart:")
    st.markdown(
        "Each graph shows **objective loss** on the left and **mean IoU** on the right. "
        "Blue is training and orange is validation. The saved checkpoint is selected by the highest validation mIoU."
    )
    if benchmark is not None:
        interpretations = {
            "unet-ce": "Best validation mIoU was 44.87% at epoch 15; the epoch-16 drop shows why the best checkpoint is saved instead of blindly using the final epoch.",
            "unet-balanced": "Best validation mIoU was 54.11% at epoch 16. The curve was still competitive at the end, so a larger maximum with early stopping may help.",
            "deeplab-ce": "Best validation mIoU was 49.14% at epoch 16. Training was still improving, but validation fluctuated.",
            "deeplab-balanced": "Best validation mIoU was 53.12% at epoch 16. The validation curve is noisy, suggesting learning-rate scheduling and repeated seeds would strengthen the experiment.",
        }
        for row in benchmark["experiments"]:
            name = row["experiment"]
            st.subheader(EXPERIMENT_LABELS[name])
            path = HISTORY_PATHS[name]
            if path.is_file():
                st.image(str(path), width="stretch", caption=interpretations[name])
            else:
                st.warning(f"Training graph not found: {path.name}")
        st.warning(
            "Recommended improvement: train with a higher maximum such as 30–50 epochs, use early stopping on "
            "validation mIoU, and reduce the learning rate when validation stops improving. This is a recommendation, "
            "not evidence that extra epochs will definitely improve the test score.",
            icon=":material/tune:",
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

with viva_tab:
    st.header("Quick examiner answers", icon=":material/quiz:")
    st.success(
        "It is **IoU** — capital I, lowercase o, capital U — meaning **Intersection over Union**. It is not LOU.",
        icon=":material/spellcheck:",
    )
    quick_answers = (
        ("How many classes?", "Five: sea, oil spill, look-alike, ship and land."),
        ("What is a look-alike?", "A region that resembles an oil spill in SAR because both may appear dark. It is not confirmed oil; possible causes include natural films, low wind, rain effects or current boundaries."),
        ("What preprocessing was used?", "RGB conversion, exact mask-colour decoding, 256 × 256 resizing, normalization, aligned flips and quarter-turn rotations. Images use bilinear resize; masks use nearest neighbour."),
        ("How was normalization performed?", "Divide RGB pixels by 255, then use (x − [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]."),
        ("How were images and masks matched?", "By the same case-insensitive filename stem. The loader rejects duplicates, missing partners and dimension mismatches, and applies identical augmentation to both."),
        ("What split was used?", "From 1,002 official training pairs: 852 training and 150 validation using seed 42. The separate official test set has 110 images."),
        ("What achieved the highest accuracy?", "U-Net Cross-entropy had the highest raw pixel accuracy: 95.92%."),
        ("What was the best segmentation model?", "Balanced U-Net, with 59.68% test mIoU. mIoU is preferred because accuracy is dominated by sea pixels."),
        ("What is class weighting?", "Rare classes contribute more to the loss. Sea has the lowest weight, 1.0. Oil spill and ship have the highest capped weight, 8.0."),
        ("What did the training graphs show?", "Loss generally decreased and mIoU generally increased, but validation fluctuated. U-Net CE peaked at epoch 15; the other best validation checkpoints occurred at epoch 16."),
        ("Would you change training after seeing the graphs?", "Test a larger maximum such as 30–50 epochs with early stopping on validation mIoU and learning-rate reduction. Extra epochs are not guaranteed to improve the test score."),
        ("Why 16 epochs?", "It was a fixed equal compute budget for the four-model comparison, not a proven optimum. No formal epoch-count sweep was performed."),
        ("Why batch size four?", "Segmentation feature maps use substantial GPU memory. Four fitted both U-Net and the larger DeepLab model at 256 × 256. GroupNorm also suits small batches."),
        ("What was the learning rate?", "0.001 for all four experiments."),
        ("What optimizer was used?", "AdamW with learning rate 0.001 and weight decay 0.0001."),
        ("Was U-Net pretrained?", "No. U-Net was trained from scratch."),
        ("Was DeepLab pretrained?", "Its ResNet50 encoder started from ImageNet weights. The ASPP and decoder were new, and the whole network was fine-tuned from epoch one."),
        ("What loss was used?", "Standard runs used sparse softmax cross-entropy from logits. Balanced runs used weighted sparse cross-entropy plus 0.5 × Dice loss."),
        ("Why sparse cross-entropy?", "Each mask pixel stores one integer class ID from 0 to 4, so one-hot categorical targets are unnecessary."),
        ("What is IoU?", "IoU = TP / (TP + FP + FN). It measures overlap between predicted and true regions."),
        ("What is mIoU?", "The mean of the five class IoUs. It gives every class comparable influence."),
        ("What is Dice?", "Dice = 2TP / (2TP + FP + FN), another region-overlap score."),
        ("Why was ship weakest?", "Ships occupy very few pixels, may shrink during resizing and receive a large IoU penalty from small positional errors."),
        ("Why did U-Net win?", "Under this setup, its multi-level skip connections preserved spatial detail, GroupNorm suited the small batch and balanced loss helped rare classes. This does not mean U-Net is always better."),
    )
    for question, answer in quick_answers:
        with st.expander(question):
            st.write(answer)

    st.subheader("Four-model scores to memorize")
    if benchmark is not None:
        st.dataframe(
            comparison_table[["Experiment", "Test mIoU (%)", "Pixel accuracy (%)", "Best epoch"]],
            hide_index=True,
            width="stretch",
            key="viva_scores",
        )
    st.code(
        "Highest raw accuracy: U-Net CE = 95.92%\n"
        "Best balanced segmentation: U-Net Balanced = 59.68% mIoU\n"
        "Learning rate = 0.001 | Batch = 4 | Epochs = 16 | Optimizer = AdamW",
        language="text",
    )

st.caption(
    "Research model, not an operational spill alert. Dark radar returns can have causes other than oil, "
    "and ship segmentation remains the weakest class in the held-out evaluation."
)
