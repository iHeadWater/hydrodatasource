"""Daily flood episodes from the simplified UKIH method in camels-flood-events v2.

The turning factor selects anchors, never scales their discharges. Flood limits
are the nearest confirmed returns to baseflow around a qualifying local peak.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

METHOD_VERSION = "camels-flood-events-v2.0.0"


@dataclass(frozen=True)
class BaseflowParameters:
    """Daily v2 defaults. Absolute flow quantities are in m³/s."""

    block_days: int = 5
    turning_factor: float = 0.9
    peak_min_q_cms: float = 0.01
    peak_relief_ratio: float = 0.5
    peak_relief_abs_cms: float = 0.005
    recovery_multiplier: float = 1.1
    recovery_abs_tolerance_cms: float = 0.01
    recovery_confirm_days: int = 2

    def __post_init__(self):
        for name in ("block_days", "recovery_confirm_days"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 < self.turning_factor <= 1 or self.recovery_multiplier < 1:
            raise ValueError(
                "Require 0 < turning_factor <= 1 and recovery_multiplier >= 1"
            )
        for name, value in vars(self).items():
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")


def _ukih(q, p):
    """Separate one valid segment, including the final partial block."""
    minima = np.array(
        [i + q[i : i + p.block_days].argmin() for i in range(0, len(q), p.block_days)]
    )
    levels = q[minima]
    scaled = p.turning_factor * levels[1:-1]
    anchors = minima[1:-1][(scaled < levels[:-2]) & (scaled < levels[2:])]
    if not len(anchors):
        return np.full_like(q, q.min()), True

    # Keep the original order of arithmetic for points close to the recovery
    # threshold. Values outside the anchors are held constant.
    base = np.empty_like(q)
    base[: anchors[0]] = q[anchors[0]]
    for left, right in zip(anchors, anchors[1:]):
        span = right - left
        base[left:right] = q[left] + (q[right] - q[left]) * np.arange(span) / span
    base[anchors[-1] :] = q[anchors[-1]]
    return np.minimum(base, q), False


def _episodes(q, base, threshold, p):
    """Return inclusive (start, end, candidate peaks) in segment coordinates."""
    relief = q - base
    ratio = np.divide(relief, base, out=np.full_like(q, np.inf), where=base > 0)
    peaks = np.flatnonzero(
        (q >= max(threshold, p.peak_min_q_cms))
        & (q > np.r_[-np.inf, q[:-1]])
        & (q >= np.r_[q[1:], -np.inf])
        & (relief >= p.peak_relief_abs_cms)
        & (ratio >= p.peak_relief_ratio)
    )
    if not len(peaks):
        return []

    near = q <= p.recovery_multiplier * base + p.recovery_abs_tolerance_cms
    n = p.recovery_confirm_days
    # Each window entirely near baseflow can delimit a rise on its last day
    # or a recession on its first day. Never search across a missing day.
    counts = np.cumsum(np.r_[0, near])
    starts = np.flatnonzero(counts[n:] - counts[:-n] == n)
    ends = starts + n - 1
    episodes = []
    for peak in peaks:
        left = ends.searchsorted(peak)
        right = starts.searchsorted(peak, side="right")
        start = ends[left - 1] if left else 0
        end = starts[right] if right < len(starts) else len(q) - 1
        if episodes and start <= episodes[-1][1]:
            old_start, old_end, candidates = episodes[-1]
            candidates.append(peak)
            episodes[-1] = (old_start, max(old_end, end), candidates)
        else:
            episodes.append((start, end, [peak]))
    return episodes


def identify_baseflow_events(
    flow: pd.Series, threshold: float, params: BaseflowParameters
):
    """Run UKIH and identify events on the validated daily grid in one pass."""
    q = flow.to_numpy()
    time = flow.index
    baseflow = np.full(len(q), np.nan)
    valid = ~np.isnan(q)
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    fallbacks = 0
    rows = []
    for lo, hi in edges.reshape(-1, 2):
        segment = q[lo:hi]
        base, fallback = _ukih(segment, params)
        fallbacks += int(fallback)
        baseflow[lo:hi] = base
        for start, end, peaks in _episodes(segment, base, threshold, params):
            flags = []
            if len(peaks) > 1:
                flags.append("multi_peak")
            if fallback:
                flags.append("baseflow_fallback")
            rows.append(
                {
                    "start_date": time[lo + start],
                    "end_date": time[lo + end],
                    "n_candidate_peaks": len(peaks),
                    "candidate_peak_dates": [time[lo + k] for k in peaks],
                    "flags": flags,
                }
            )
    metadata = {
        "method_version": METHOD_VERSION,
        "method_params": vars(params).copy(),
        "segments": len(edges) // 2,
        "segments_fallback": fallbacks,
    }
    return rows, baseflow, metadata
