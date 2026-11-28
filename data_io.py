"""Pair official splits, audit exact labels, and prepare training tensors."""
from pathlib import Path
from functools import lru_cache

import numpy as np
from PIL import Image

NAMES = ("Sea", "Oil spill", "Look-alike", "Ship", "Land")
COLORS = np.array([(0, 0, 0), (0, 255, 255), (255, 0, 0), (153, 76, 0), (0, 153, 0)], dtype=np.uint8)
MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def split_pairs(root, split):
    """Find exactly one split folder containing matching image and mask folders."""
    candidates = []
    for folder in [root, *root.rglob("*")]:
        if not folder.is_dir() or folder.name.lower() not in {split, split + "ing"}:
            continue
        subdirs = {p.name.lower(): p for p in folder.iterdir() if p.is_dir()}
        images = next((subdirs[key] for key in ("images", "image", "imgs") if key in subdirs), None)
        masks = next((subdirs[key] for key in ("labels", "label", "masks", "mask", "annotations") if key in subdirs), None)
        if images is not None and masks is not None:
            candidates.append((images, masks))
    if len(candidates) != 1:
        raise ValueError(f"Expected one {split}/images + {split}/labels directory pair under {root}; found {candidates}")

    def indexed(folder):
        files = {}
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() in EXTENSIONS and path.is_file():
                key = path.stem.casefold()
                if key in files:
                    raise ValueError(f"Duplicate stem: {path}")
                files[key] = path
        return files

    images, masks = map(indexed, candidates[0])
    if not images or images.keys() != masks.keys():
        raise ValueError(f"Unmatched {split} stems: {sorted(images.keys() ^ masks.keys())[:10]}")
    return [(images[key], masks[key]) for key in sorted(images)]


def decode(mask, ignore_unknown=False):
    """Accept real ID masks or decode palette/RGB masks by exact color."""
    raw = np.asarray(mask)
    if mask.mode != "P" and raw.ndim == 2 and raw.min() >= 0 and raw.max() < len(NAMES):
        return raw.astype(np.uint8)
    rgb = np.asarray(mask.convert("RGB"))
    ids = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    packed = (rgb[..., 0].astype(np.uint32) << 16) | (rgb[..., 1].astype(np.uint32) << 8) | rgb[..., 2].astype(np.uint32)
    for index, color in enumerate(COLORS):
        code = (int(color[0]) << 16) | (int(color[1]) << 8) | int(color[2])
        ids[packed == code] = index
    if np.any(ids == 255) and not ignore_unknown:
        unexpected = np.unique(rgb[ids == 255], axis=0)
        raise ValueError(f"Unknown mask colors: {unexpected[:10].tolist()}")
    return ids


def read_pair(pair, ignore_unknown=False):
    image_path, mask_path = pair
    with Image.open(image_path) as source, Image.open(mask_path) as mask:
        if source.size != mask.size:
            raise ValueError(f"Image and mask dimensions disagree: {image_path}, {mask_path}")
        try:
            return source.convert("RGB"), decode(mask, ignore_unknown)
        except ValueError as error:
            raise ValueError(f"{mask_path}: {error}") from error


def audit(pairs, ignore_unknown=False):
    counts = np.zeros(len(NAMES), dtype=np.int64)
    dimensions = {}
    ignored = 0
    for pair in pairs:
        image, ids = read_pair(pair, ignore_unknown)
        ignored += int((ids == 255).sum())
        counts += np.bincount(ids[ids < len(NAMES)].ravel(), minlength=len(NAMES))
        key = f"{image.width}x{image.height}"
        dimensions[key] = dimensions.get(key, 0) + 1
    return {"images": len(pairs), "dimensions": dimensions, "pixel_counts": counts.tolist(), "ignored_pixels": ignored}


@lru_cache(maxsize=1200)
def resized_pair(image_path, mask_path, size, ignore_unknown=False):
    """Cache immutable uint8 resized tiles (~256 MiB for this dataset at 256px)."""
    image, ids = read_pair((image_path, mask_path), ignore_unknown)
    shape = (size, size)
    return (np.asarray(image.resize(shape, Image.Resampling.BILINEAR)),
            np.asarray(Image.fromarray(ids).resize(shape, Image.Resampling.NEAREST)))


class Tiles:
    def __init__(self, pairs, size, augment=False, ignore_unknown=False):
        self.pairs = pairs
        self.size = (size, size)
        self.augment = augment
        self.ignore_unknown = ignore_unknown

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image, ids = resized_pair(*self.pairs[index], self.size[0], self.ignore_unknown)
        if self.augment:
            if np.random.random() < .5:
                image, ids = np.flip(image, axis=1), np.flip(ids, axis=1)
            turns = int(np.random.randint(0, 4))
            image, ids = np.rot90(image, turns), np.rot90(ids, turns)
        x = image.copy().astype(np.float32) / 255
        y = ids.copy().astype(np.int32)
        return (x - MEAN) / STD, y, self.pairs[index][0].stem
