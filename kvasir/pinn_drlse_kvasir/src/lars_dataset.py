from __future__ import annotations

from src.kvasir_dataset import *  # noqa: F403
from src.kvasir_dataset import KVASIR_CLASSES, KVASIR_COLORS, KvasirSegmentation, find_kvasir_root, find_kvasir_samples


LARS_CLASSES = KVASIR_CLASSES
LARS_COLORS = KVASIR_COLORS
LaRSSemanticSegmentation = KvasirSegmentation
find_lars_root = find_kvasir_root
find_lars_samples = find_kvasir_samples
