"""Progressively truncate and scale total daily precipitation on the event grid."""

from dataclasses import dataclass
from decimal import Decimal

import numpy as np
import pandas as pd
import xarray as xr

DEFAULT_SCALES = (0.67, 0.80, 1.25, 1.50)


@dataclass(frozen=True)
class ProgressiveRainfall:
    """Retain each prefix of wet days, in time order, for every scale."""

    scales: tuple[float, ...] = DEFAULT_SCALES
    wet_threshold: float = 0.0

    def __post_init__(self):
        if not self.scales or any(not np.isfinite(a) or a <= 0 for a in self.scales):
            raise ValueError("scales must contain finite positive factors")
        if len(set(self.scales)) != len(self.scales):
            raise ValueError("scales must be distinct for unique scenario IDs")
        if not np.isfinite(self.wet_threshold) or self.wet_threshold < 0:
            raise ValueError("wet_threshold must be finite and nonnegative")

    def wet_indices(self, rain):
        """Find wet positions within the event, excluding all warmup days."""
        return np.flatnonzero(rain > self.wet_threshold)

    def generate(self, event_id, rain, wet):
        """Return the scenario table and one float64 matrix for this event."""
        time = rain.index
        p = rain.to_numpy(dtype=np.float64)
        m = len(wet)
        k = np.repeat(np.arange(1, m + 1), len(self.scales))
        factors = np.tile(self.scales, m)
        cut = wet[k - 1]
        # Work on the original calendar so dry gaps and the recession survive.
        values = np.zeros((len(k), len(time)), dtype=np.float64)
        retained = np.zeros_like(p)
        totals = []
        for i, pos in enumerate(wet):
            retained[pos] = p[pos]
            left = i * len(self.scales)
            values[left : left + len(self.scales)] = np.multiply.outer(
                self.scales, retained
            )
            totals.append(retained[: pos + 1].sum())

        # Preserve the historical A67, A80, A125, A150 suffixes without
        # rounding distinct user-specified factors to the same ID.
        labels = [format((Decimal(str(a)) * 100).normalize(), "f") for a in self.scales]
        ids = [
            f"{event_id}-K{count}-A{label}"
            for count in range(1, m + 1)
            for label in labels
        ]
        next_wet = time[wet[1:]].append(pd.DatetimeIndex([pd.NaT]))
        table = pd.DataFrame(
            {
                "scenario_id": ids,
                "source_event_id": event_id,
                "scenario_type": np.where(k == m, "scale_only", "cut_scale"),
                "k": k,
                "m": m,
                "scale": factors,
                "cut_index": cut,
                "cut_date": time[cut],
                "first_removed_date": next_wet[k - 1],
                "original_total": p.sum(),
                "retained_total": np.repeat(totals, len(self.scales)),
                "augmented_total": values.sum(axis=1),
            }
        )
        rainfall = xr.DataArray(
            values,
            dims=("scenario", "time"),
            coords={"scenario": ids, "time": time.to_numpy()},
            name="P_aug",
            attrs={"units": "mm/d", "source_event_id": event_id},
        )
        return table, rainfall
