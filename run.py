"""Run the four controlled experiments and evaluate validation-selected weights."""
import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os
os.environ["KERAS_BACKEND"] = "tensorflow"
import zipfile
import keras
import tensorflow as tf

from data_io import COLORS, MEAN, NAMES, STD, Tiles, audit, split_pairs
from metrics import confusion, SegmentationLoss, scores
from models import DeepLabV3Plus, UNet

EXPERIMENTS = {"unet-ce": ("unet", False), "unet-balanced": ("unet", True),
               "deeplab-ce": ("deeplab", False), "deeplab-balanced": ("deeplab", True)}


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def save_checkpoint(path, model, state=None):
    temp = path.with_name(path.stem + ".tmp.keras")
    model.save(temp)
    if state is not None:
        with zipfile.ZipFile(temp, "a") as archive:
            archive.writestr("sar_state.json", json.dumps(state, allow_nan=False))
    temp.replace(path)


def checkpoint_state(path):
    with zipfile.ZipFile(path) as archive:
        return json.loads(archive.read("sar_state.json"))


def seed(value):
    keras.utils.set_random_seed(value)


def loader(pairs, args, training=False, epoch=0, ignore_unknown=False):
    tiles = Tiles(pairs, args.size, training, ignore_unknown)
    order = np.arange(len(tiles))
    if training:
        np.random.default_rng(args.seed + epoch).shuffle(order)
    for start in range(0, len(order), args.batch):
        items = [tiles[int(i)] for i in order[start:start + args.batch]]
        yield (np.stack([item[0] for item in items]), np.stack([item[1] for item in items]),
               [item[2] for item in items])


def visualize(panels, path):
    fig, axes = plt.subplots(len(panels), len(panels[0][1]), squeeze=False,
                             figsize=(4 * len(panels[0][1]), 3.2 * len(panels)))
    for row, (name, images) in zip(axes, panels):
        for ax, (title, image) in zip(row, images):
            ax.imshow(image, interpolation="nearest")
            ax.set_title(f"{name} | {title}", fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def color_mask(mask):
    rgb = np.full((*mask.shape, 3), 127, dtype=np.uint8)
    valid = mask != 255
    rgb[valid] = COLORS[mask[valid]]
    return rgb


def image_for_display(image):
    return np.clip(np.asarray(image) * STD + MEAN, 0, 1)


def steps(model, loss_fn, optimizer):
    @tf.function(reduce_retracing=True)
    def training(x, y):
        with tf.GradientTape() as tape:
            logits = model(x, training=True)
            loss = loss_fn(y, logits)
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss, tf.argmax(logits, axis=-1, output_type=tf.int32)

    @tf.function(reduce_retracing=True)
    def validation(x, y):
        logits = model(x, training=False)
        return loss_fn(y, logits), tf.argmax(logits, axis=-1, output_type=tf.int32)
    return training, validation


def pass_epoch(model, batches, device, weights, optimizer=None, collect=False, step=None):
    total_loss, total_images = 0., 0
    matrix = np.zeros((5, 5), dtype=np.int64)
    selected = {}
    if step is None:
        _, step = steps(model, SegmentationLoss(weights), None)
    start = time.perf_counter()
    for batch_index, (x, y, names) in enumerate(batches, 1):
        loss, predicted = step(x, y)
        predictions = predicted.numpy()
        matrix += confusion(predictions, y)
        total_loss += float(loss) * len(x)
        total_images += len(x)
        if optimizer is not None and batch_index % 25 == 0:
            print(f"  trained {total_images} images in {time.perf_counter() - start:.0f}s", flush=True)
        if collect:
            for image, target, pred, name in zip(x, y, predictions, names):
                oil_errors = np.count_nonzero(((target == 1) & (pred == 2)) | ((target == 2) & (pred == 1)))
                ship_misses = np.count_nonzero((target == 3) & (pred != 3))
                for kind, count in [("First test tile", 1), ("Oil/look-alike errors", oil_errors), ("Missed ship pixels", ship_misses)]:
                    if count > selected.get(kind, (0, None))[0]:
                        selected[kind] = (count, (name, [("SAR", image_for_display(image)),
                            ("Ground truth", color_mask(target)), ("Prediction", COLORS[pred])]))
    return {"loss": total_loss / total_images, **scores(matrix)}, selected


def make_model(architecture, pretrained, size=256):
    return UNet(size) if architecture == "unet" else DeepLabV3Plus(pretrained, size)


def plot_history(history, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, metric, label in zip(axes, ("loss", "miou"), ("Objective loss", "Mean IoU")):
        for split in ("train", "validation"):
            ax.plot([row["epoch"] for row in history], [row[split][metric] for row in history],
                    marker="o", markersize=3, label=split)
        ax.set(xlabel="Epoch", ylabel=label)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_confusion(matrix, path):
    values = np.asarray(matrix)
    normalized = values / np.maximum(values.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
    ax.set(xticks=range(5), yticks=range(5), xticklabels=NAMES, yticklabels=NAMES,
           xlabel="Predicted class", ylabel="True class")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    for i, j in np.ndindex(5, 5):
        ax.text(j, i, f"{normalized[i, j]:.2f}", ha="center", va="center",
                color="white" if normalized[i, j] > .55 else "black")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def train(args, name, train_pairs, validation_pairs, weights, split_manifest):
    architecture, balanced = EXPERIMENTS[name]
    weights = weights if balanced else None
    directory = args.out / name
    directory.mkdir(exist_ok=True)
    latest = directory / "latest.keras"
    checkpoint = checkpoint_state(latest) if latest.exists() else None
    config = {"architecture": architecture, "balanced": balanced, "framework": "keras-tensorflow",
              "encoder_weights": "ResNet50 ImageNet" if architecture == "deeplab" and not args.smoke else None,
              "size": args.size, "batch": args.batch, "seed": args.seed, "lr": args.lr,
              "weight_decay": 1e-4, "device": args.device, "smoke": args.smoke, "split": split_manifest,
              "class_weights": weights.tolist() if balanced else None}
    if checkpoint and {**checkpoint["config"], "device": args.device} != config:
        raise ValueError(f"Configuration changed for {name}. Use a new output directory.")
    keras.backend.clear_session()
    seed(args.seed)
    loss_fn = SegmentationLoss(weights)
    if checkpoint:
        model = keras.models.load_model(latest)
        history, best_score, best_epoch = (checkpoint[key] for key in ("history", "best_score", "best_epoch"))
    else:
        model = make_model(architecture, config["encoder_weights"] is not None, args.size)
        model.compile(optimizer=keras.optimizers.AdamW(learning_rate=args.lr, weight_decay=1e-4), loss=loss_fn)
        # Build slots before saving so optimizer state round-trips fully.
        model.optimizer.build(model.trainable_variables)
        history, best_score, best_epoch = [], -1., 0
    if len(history) > args.epochs:
        raise ValueError("The output already contains more epochs than requested.")
    training_step, validation_step = steps(model, loss_fn, model.optimizer)
    write_json(directory / "config.json", {**config, "epochs": args.epochs})
    for epoch in range(len(history) + 1, args.epochs + 1):
        start = time.perf_counter()
        seed(args.seed + epoch)
        print(f"{name}: starting epoch {epoch}/{args.epochs}", flush=True)
        tr, _ = pass_epoch(model, loader(train_pairs, args, True, epoch), args.device, weights,
                           optimizer=model.optimizer, step=training_step)
        val, _ = pass_epoch(model, loader(validation_pairs, args), args.device, weights, step=validation_step)
        history.append({"epoch": epoch, "device": args.device, "train": tr, "validation": val,
                        "seconds": time.perf_counter() - start})
        improved = val["miou"] > best_score
        if improved:
            best_score, best_epoch = val["miou"], epoch
        state = {"history": history, "config": config, "best_score": best_score, "best_epoch": best_epoch}
        if improved:
            save_checkpoint(directory / "best.keras", model, state)
        save_checkpoint(latest, model, state)
        write_json(directory / "history.json", history)
        seconds_per_epoch = np.mean([row["seconds"] for row in history[-3:]])
        remaining = seconds_per_epoch * (args.epochs - epoch)
        write_json(args.out / "progress.json", {"experiment": name, "epoch": epoch,
            "epochs": args.epochs, "seconds_per_epoch": float(seconds_per_epoch),
            "experiment_remaining_seconds": float(remaining), "validation_miou": val["miou"]})
        print(f"{name} epoch {epoch}: train mIoU={tr['miou']:.3f} val mIoU={val['miou']:.3f}; "
              f"{seconds_per_epoch:.0f}s/epoch; remaining for this experiment: {remaining / 60:.1f} min", flush=True)
    plot_history(history, directory / "history.png")
    return {"experiment": name, "best_epoch": best_epoch, "val_miou": best_score,
            "seconds": sum(row["seconds"] for row in history)}


def resized_weights(pairs, size):
    counts = np.zeros(5, dtype=np.int64)
    for _, mask, _ in Tiles(pairs, size):
        counts += np.bincount(mask.ravel(), minlength=5)
    if (counts == 0).any():
        raise ValueError(f"Every training class must survive resizing. Counts: {counts.tolist()}")
    weights = np.sqrt(counts.max() / counts).clip(1, 8)
    return weights.astype(np.float32), counts.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/final"))
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if tf.config.list_physical_devices("GPU") else "cpu")
    parser.add_argument("--smoke", action="store_true", help="Run synthetic fixture without encoder weights.")
    parser.add_argument("--train-only", action="store_true", help="Stop before opening the official test set.")
    parser.add_argument("--experiment", choices=EXPERIMENTS, action="append",
                        help="Select training runs. Requires --train-only.")
    args = parser.parse_args()
    if args.experiment and not args.train_only:
        parser.error("--experiment requires --train-only.")
    if args.epochs < 1 or args.batch < 1 or args.size < 32 or args.size % 16:
        parser.error("Use positive epochs and batch size, and an image size divisible by 16 and at least 32.")
    if args.device == "cpu":
        tf.config.set_visible_devices([], "GPU")
        tf.config.threading.set_intra_op_parallelism_threads(4)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    if args.device == "cuda" and not tf.config.list_physical_devices("GPU"):
        parser.error("No TensorFlow GPU is available. Use --device cpu or a Linux/WSL2 TensorFlow GPU environment.")
    if args.smoke != (args.data / "SYNTHETIC_FIXTURE").is_file():
        parser.error("Synthetic data must be explicitly marked and run with --smoke.")
    args.out.mkdir(parents=True, exist_ok=True)
    official = split_pairs(args.data, "train")
    if not args.smoke and len(official) != 1002:
        raise ValueError(f"Expected 1002 official training pairs, found {len(official)}.")
    permutation = np.random.default_rng(args.seed).permutation(len(official))
    n_val = max(1, round(.15 * len(official)))
    validation_pairs = [official[i] for i in permutation[:n_val]]
    train_pairs = [official[i] for i in permutation[n_val:]]
    split_manifest = {"train": [p[0].stem for p in train_pairs], "validation": [p[0].stem for p in validation_pairs]}
    print(f"Preparing {len(train_pairs)} train / {len(validation_pairs)} validation tiles...", flush=True)
    weights, counts = resized_weights(train_pairs, args.size)
    print("Auditing original image and mask pixels...", flush=True)
    write_json(args.out / "audit.json", {"train": audit(train_pairs), "validation": audit(validation_pairs),
                                       "resized_train_counts": counts, "class_names": NAMES, "rgb": COLORS.tolist()})
    samples = []
    for x, y, name in list(Tiles(validation_pairs[:4], args.size)):
        samples.append((name, [("SAR", image_for_display(x)), ("Ground truth", COLORS[y])]))
    visualize(samples, args.out / "dataset-preview.png")
    rows = [train(args, name, train_pairs, validation_pairs, weights, split_manifest) for name in dict.fromkeys(args.experiment or EXPERIMENTS)]
    if args.train_only:
        return
    test = split_pairs(args.data, "test")
    if not args.smoke and len(test) != 110:
        raise ValueError(f"Expected 110 official test pairs, found {len(test)}.")
    write_json(args.out / "test-audit.json", audit(test, ignore_unknown=True))
    for row in rows:
        name = row["experiment"]
        directory = args.out / name
        keras.backend.clear_session()
        model = keras.models.load_model(directory / "best.keras", compile=False)
        metrics, selected = pass_epoch(model, loader(test, args, ignore_unknown=True), args.device, None, collect=True)
        del metrics["loss"]
        metrics["ignored_pixels"] = len(test) * args.size ** 2 - int(np.asarray(metrics["confusion"]).sum())
        row.update(metrics)
        plot_confusion(metrics["confusion"], directory / "confusion.png")
        visualize([panel for _, panel in selected.values()], directory / "predictions.png")
        row["examples"] = {kind: {"tile": panel[0], "pixels": int(count) if kind != "First test tile" else None}
                           for kind, (count, panel) in selected.items()}
    write_json(args.out / "results.json", {"synthetic": args.smoke, "test_images": len(test),
                                         "test_unknown_color_policy": "Ignore label 255 in loss and metrics; no guessed classes",
                                         "device": tf.config.list_physical_devices("GPU")[0].name if args.device == "cuda" else "CPU",
                                         "experiments": rows})
    print(f"Results written to {args.out / 'results.json'}")


if __name__ == "__main__":
    main()
