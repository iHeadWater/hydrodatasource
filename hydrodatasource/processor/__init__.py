"""Public processors for flood identification and rainfall augmentation."""

from .flood_events import (
    FloodEventResult,
    get_flood_events,
    identify_flood_events,
    mark_flood_events,
)
from .rainfall_augmentation import (
    RainfallAugmentationResult,
    augment_flood_events,
    augment_rainfall,
    preview_augmentation,
)

__all__ = [
    "FloodEventResult",
    "get_flood_events",
    "identify_flood_events",
    "mark_flood_events",
    "RainfallAugmentationResult",
    "augment_flood_events",
    "augment_rainfall",
    "preview_augmentation",
]
