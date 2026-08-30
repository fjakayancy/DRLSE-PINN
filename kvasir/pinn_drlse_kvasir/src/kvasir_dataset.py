from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


KVASIR_CLASSES = [
    "background",
    "polyp",
]

KVASIR_COLORS = np.array(
    [
        [0, 0, 0],
        [0, 220, 255],
    ],
    dtype=np.uint8,
)

DEFAULT_DATA_DIR = Path(r"G:\segmentation_data\kvasir-seg")
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
IGNORE_INDEX = 255
NUM_CLASSES = len(KVASIR_CLASSES)
VALID_SPLITS = {"train", "val", "test"}
DEFAULT_SPLIT_SEED = 42
DEFAULT_SPLIT_RATIOS = (0.8, 0.1, 0.1)
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


class KvasirSegmentation(Dataset):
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
            raise ValueError(f"Unknown Kvasir split: {split}")
        if image_height % 16 != 0 or image_width % 16 != 0:
            raise ValueError("image_height and image_width must be divisible by 16 for this U-Net.")

        self.data_dir = find_kvasir_root(Path(data_dir))
        self.split = split
        self.split_dir = Path(split_dir) if split_dir is not None else None
        self.image_height = image_height
        self.image_width = image_width
        self.augment = augment
        self.samples = find_kvasir_samples(self.data_dir, split, self.split_dir)
        if max_samples is not None:
            self.samples = self.samples[:max_samples]
        if not self.samples:
            raise FileNotFoundError(f"No Kvasir-SEG samples found for split={split!r} under {data_dir}.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, mask_path = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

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
) -> KvasirSegmentation:
    if augment is None:
        augment = split == "train"
    return KvasirSegmentation(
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
) -> KvasirSegmentation:
    return create_dataset(data_dir, "train", image_height, image_width, max_samples, split_dir, augment=True)


def create_val_dataset(
    data_dir: Path,
    image_height: int,
    image_width: int,
    max_samples: int | None = None,
    split_dir: Path | None = None,
) -> KvasirSegmentation:
    return create_dataset(data_dir, "val", image_height, image_width, max_samples, split_dir, augment=False)


def create_test_dataset(
    data_dir: Path,
    image_height: int,
    image_width: int,
    max_samples: int | None = None,
    split_dir: Path | None = None,
) -> KvasirSegmentation:
    return create_dataset(data_dir, "test", image_height, image_width, max_samples, split_dir, augment=False)


def find_kvasir_root(data_dir: Path) -> Path:
    candidates = [data_dir, data_dir / "kvasir-seg", data_dir / "Kvasir-SEG"]
    for candidate in candidates:
        if (candidate / "images").is_dir() and (candidate / "masks").is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not find Kvasir-SEG folders. Expected images and masks under "
        f"{data_dir}, {data_dir / 'kvasir-seg'}, or {data_dir / 'Kvasir-SEG'}."
    )


def split_file_for(kvasir_root: Path, split: str, split_dir: Path | None = None) -> Path | None:
    base = Path(split_dir) if split_dir is not None else kvasir_root / "splits"
    split_file = Path(base) / f"{split}.txt"
    if split_dir is not None and not split_file.is_file():
        raise FileNotFoundError(f"Kvasir split file not found: {split_file}")
    return split_file if split_file.is_file() else None


def find_kvasir_samples(kvasir_root: Path, split: str, split_dir: Path | None = None) -> list[tuple[Path, Path]]:
    image_map = collect_files_by_stem(kvasir_root / "images")
    mask_map = collect_files_by_stem(kvasir_root / "masks")
    sample_ids = sorted(set(image_map) & set(mask_map))
    if not sample_ids:
        raise FileNotFoundError(f"No paired Kvasir images/masks found under {kvasir_root}.")

    split_file = split_file_for(kvasir_root, split, split_dir)
    if split_file is not None:
        selected_ids = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        selected_ids = auto_split_ids(sample_ids, split)

    samples: list[tuple[Path, Path]] = []
    for sample_id in selected_ids:
        if sample_id not in image_map:
            raise FileNotFoundError(f"Missing Kvasir image for sample_id={sample_id!r}")
        if sample_id not in mask_map:
            raise FileNotFoundError(f"Missing Kvasir mask for sample_id={sample_id!r}")
        samples.append((image_map[sample_id], mask_map[sample_id]))
    return samples


def collect_files_by_stem(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")
    files: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            files[path.stem] = path
    return files


def auto_split_ids(sample_ids: list[str], split: str) -> list[str]:
    ids = list(sample_ids)
    rng = random.Random(DEFAULT_SPLIT_SEED)
    rng.shuffle(ids)

    total = len(ids)
    train_ratio, val_ratio, test_ratio = DEFAULT_SPLIT_RATIOS
    ratio_sum = train_ratio + val_ratio + test_ratio
    train_count = round(total * train_ratio / ratio_sum)
    val_count = round(total * val_ratio / ratio_sum)
    splits = {
        "train": sorted(ids[:train_count]),
        "val": sorted(ids[train_count : train_count + val_count]),
        "test": sorted(ids[train_count + val_count :]),
    }
    return splits[split]


def write_default_split_files(data_dir: Path, output_dir: Path | None = None) -> dict[str, int]:
    root = find_kvasir_root(data_dir)
    image_map = collect_files_by_stem(root / "images")
    mask_map = collect_files_by_stem(root / "masks")
    sample_ids = sorted(set(image_map) & set(mask_map))
    split_output = output_dir or (root / "splits")
    split_output.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for split in ("train", "val", "test"):
        ids = auto_split_ids(sample_ids, split)
        (split_output / f"{split}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        counts[split] = len(ids)
    return counts


def preprocess_image(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    return (tensor - IMAGENET_MEAN) / IMAGENET_STD


def preprocess_mask(mask: Image.Image) -> torch.Tensor:
    array = np.asarray(mask.convert("L"), dtype=np.uint8)
    binary = (array >= 128).astype(np.int64)
    return torch.from_numpy(binary)


def denormalize_image(image_tensor: torch.Tensor) -> np.ndarray:
    image = image_tensor.detach().cpu() * IMAGENET_STD + IMAGENET_MEAN
    return image.clamp(0, 1).permute(1, 2, 0).numpy()


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    safe = mask.copy()
    safe[safe == IGNORE_INDEX] = 0
    safe = np.clip(safe, 0, NUM_CLASSES - 1)
    rgb = KVASIR_COLORS[safe]
    rgb[mask == IGNORE_INDEX] = np.array([255, 255, 255], dtype=np.uint8)
    return rgb
