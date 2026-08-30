from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


LARS_CLASSES = [
    "background_unknown",
    "static_obstacle",
    "water",
    "sky",
    "dynamic_obstacle",
]

LARS_COLORS = np.array(
    [
        [0, 0, 0],
        [255, 212, 25],
        [70, 245, 255],
        [170, 0, 255],
        [255, 39, 43],
    ],
    dtype=np.uint8,
)

DEFAULT_DATA_DIR = Path(r"G:\segmentation_data\LaRS_5class_semantic")
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
IGNORE_INDEX = 255
NUM_CLASSES = len(LARS_CLASSES)
VALID_SPLITS = {"train", "val", "test"}


class LaRSSemanticSegmentation(Dataset):
    def __init__(
        self,
        data_dir: Path,
        split: str,
        image_height: int,
        image_width: int,
        augment: bool = False,
        max_samples: int | None = None,
        split_dir: Path | None = None,
    ) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(f"Unknown LaRS split: {split}")
        if image_height % 16 != 0 or image_width % 16 != 0:
            raise ValueError("image_height and image_width must be divisible by 16 for this U-Net.")

        self.data_dir = find_lars_root(Path(data_dir))
        self.split = split
        self.split_dir = Path(split_dir) if split_dir is not None else self.data_dir / "splits"
        self.image_height = image_height
        self.image_width = image_width
        self.augment = augment
        self.samples = find_lars_samples(self.data_dir, split, self.split_dir)
        if max_samples is not None:
            self.samples = self.samples[:max_samples]
        if not self.samples:
            raise FileNotFoundError(f"No LaRS samples found for split={split!r} under {data_dir}.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, mask_path = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path)

        if self.augment and random.random() < 0.5:
            image = ImageOps.mirror(image)
            mask = ImageOps.mirror(mask)

        image = image.resize((self.image_width, self.image_height), resample=Image.Resampling.BILINEAR)
        mask = mask.resize((self.image_width, self.image_height), resample=Image.Resampling.NEAREST)
        return preprocess_image(image), preprocess_mask(mask)


def create_dataset(
    data_dir: Path,
    split: str,
    image_height: int,
    image_width: int,
    max_samples: int | None = None,
    split_dir: Path | None = None,
    augment: bool | None = None,
) -> LaRSSemanticSegmentation:
    if augment is None:
        augment = split == "train"
    return LaRSSemanticSegmentation(
        data_dir,
        split,
        image_height,
        image_width,
        augment=augment,
        max_samples=max_samples,
        split_dir=split_dir,
    )


def create_train_dataset(
    data_dir: Path,
    image_height: int,
    image_width: int,
    max_samples: int | None = None,
    split_dir: Path | None = None,
) -> LaRSSemanticSegmentation:
    return create_dataset(data_dir, "train", image_height, image_width, max_samples, split_dir, augment=True)


def create_val_dataset(
    data_dir: Path,
    image_height: int,
    image_width: int,
    max_samples: int | None = None,
    split_dir: Path | None = None,
) -> LaRSSemanticSegmentation:
    return create_dataset(data_dir, "val", image_height, image_width, max_samples, split_dir, augment=False)


def create_test_dataset(
    data_dir: Path,
    image_height: int,
    image_width: int,
    max_samples: int | None = None,
    split_dir: Path | None = None,
) -> LaRSSemanticSegmentation:
    return create_dataset(data_dir, "test", image_height, image_width, max_samples, split_dir, augment=False)


def find_lars_root(data_dir: Path) -> Path:
    candidates = [data_dir, data_dir / "LaRS_5class_semantic"]
    for candidate in candidates:
        if (candidate / "images").is_dir() and (candidate / "masks").is_dir() and (candidate / "splits").is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not find LaRS_5class_semantic folders. Expected images, masks, and splits under "
        f"{data_dir} or {data_dir / 'LaRS_5class_semantic'}."
    )


def split_file_for(lars_root: Path, split: str, split_dir: Path | None = None) -> Path:
    base = split_dir if split_dir is not None else lars_root / "splits"
    split_file = Path(base) / f"{split}.txt"
    if not split_file.is_file():
        raise FileNotFoundError(f"LaRS split file not found: {split_file}")
    return split_file


def find_lars_samples(lars_root: Path, split: str, split_dir: Path | None = None) -> list[tuple[Path, Path]]:
    split_file = split_file_for(lars_root, split, split_dir)
    sample_ids = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    image_dir = lars_root / "images" / split
    mask_dir = lars_root / "masks" / split
    samples: list[tuple[Path, Path]] = []
    for sample_id in sample_ids:
        image_path = find_image_file(image_dir, sample_id)
        mask_path = mask_dir / f"{sample_id}.png"
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing LaRS mask: {mask_path}")
        samples.append((image_path, mask_path))
    return samples


def find_image_file(image_dir: Path, sample_id: str) -> Path:
    for suffix in (".jpg", ".jpeg", ".png"):
        path = image_dir / f"{sample_id}{suffix}"
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing LaRS image for sample_id={sample_id!r} under {image_dir}")


def preprocess_image(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    return (tensor - IMAGENET_MEAN) / IMAGENET_STD


def preprocess_mask(mask: Image.Image) -> torch.Tensor:
    array = np.asarray(mask, dtype=np.uint8)
    valid = (array < NUM_CLASSES) | (array == IGNORE_INDEX)
    array = np.where(valid, array, IGNORE_INDEX).astype(np.int64)
    return torch.from_numpy(array)


def denormalize_image(image_tensor: torch.Tensor) -> np.ndarray:
    image = image_tensor.detach().cpu() * IMAGENET_STD + IMAGENET_MEAN
    return image.clamp(0, 1).permute(1, 2, 0).numpy()


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    safe = mask.copy()
    safe[safe == IGNORE_INDEX] = 0
    safe = np.clip(safe, 0, NUM_CLASSES - 1)
    rgb = LARS_COLORS[safe]
    rgb[mask == IGNORE_INDEX] = np.array([255, 255, 255], dtype=np.uint8)
    return rgb
