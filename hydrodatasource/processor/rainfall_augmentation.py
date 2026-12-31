"""Rainfall-only augmentation of daily training floods."""

from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import xarray as xr

from .flood_events import FloodEventResult
from .progressive_rainfall import DEFAULT_SCALES, ProgressiveRainfall


@dataclass
class RainfallAugmentationResult:
    """Scenario index, variable-length rainfall matrices and original forcings.

    Each rainfall array is keyed by source event ID and covers only event days.
    The original forcing, including any warmup, is stored once per event.
    """

    scenarios: pd.DataFrame
    rainfall: dict[str, xr.DataArray]
    source_events: pd.DataFrame
    source_forcing: dict[str, pd.DataFrame]
    metadata: dict

    def scenario_forcing(self, scenario_id: str) -> pd.DataFrame:
        """Materialize one forcing with unchanged history, T and PET, without Q."""
        key = self.scenarios.at[scenario_id, "source_event_id"]
        frame = self.source_forcing[key].copy()
        rain = self.rainfall[key].sel(scenario=scenario_id)
        frame.loc[rain.time.values, "rain"] = rain.values
        return frame


def _check_rain_unit(rain):
    if rain.attrs.get("units", "mm/d") not in (
        "mm",
        "mm/day",
        "mm/d",
        "mm/1d",
        "mm/24h",
    ):
        raise ValueError("Daily rain must be in mm per day")


def _selected_events(events, source_event_ids, rain, warmup_length):
    if events.metadata["step_hours"] != 24:
        raise ValueError("Rainfall augmentation requires daily events")
    if source_event_ids is None or isinstance(source_event_ids, str):
        raise ValueError("Pass a collection of training source_event_ids")
    ids = list(source_event_ids)
    catalog = events.events.set_index("event_id", drop=False)
    if not ids or len(set(ids)) != len(ids) or not set(ids).issubset(catalog.index):
        raise ValueError(
            "source_event_ids must be nonempty, unique and in the event table"
        )
    if rain is not None:
        if not isinstance(rain, pd.Series) or not isinstance(
            rain.index, pd.DatetimeIndex
        ):
            raise TypeError("Provide a daily rain Series indexed by date")
        _check_rain_unit(rain)
    selected = replace(events, events=catalog.loc[ids])
    for key, frame in selected.iter_events(warmup_length):
        row = catalog.loc[key]
        if frame.index[0] != row.start_date - pd.Timedelta(days=warmup_length):
            raise ValueError(f"{key} has insufficient warmup history")
        if rain is not None:
            frame["rain"] = rain.reindex(frame.index)
        yield row.basin_id, key, frame


def _process(frames, method, scales, wet_threshold, warmup_length, *, preview=False):
    if method != "progressive":
        raise ValueError("Unknown rainfall augmentation method. Choose 'progressive'")
    if not isinstance(warmup_length, int) or warmup_length < 0:
        raise ValueError("warmup_length must be a nonnegative integer")
    recipe = ProgressiveRainfall(tuple(float(a) for a in scales), wet_threshold)
    sources = []
    tables = []
    rainfall = {}
    forcing = {}
    for basin, key, frame in frames:
        if "rain" not in frame:
            raise ValueError("Provide rain in the flood series or as a separate Series")
        if len(frame) <= warmup_length:
            raise ValueError("At least one event day must follow the warmup")
        time = frame.index
        if not isinstance(time, pd.DatetimeIndex) or not time.equals(
            pd.date_range(time[0], periods=len(time), freq="D")
        ):
            raise ValueError(f"{key} requires complete, ordered daily timestamps")
        columns = [c for c in ("rain", "T", "PET") if c in frame]
        weather = frame[columns].copy()
        weather["rain"] = weather.rain.astype(float)
        if (
            not np.isfinite(weather.to_numpy(dtype=float)).all()
            or (weather.rain < 0).any()
        ):
            raise ValueError(f"{key} requires finite forcings and nonnegative rain")

        event = weather.rain.iloc[warmup_length:]
        wet = recipe.wet_indices(event.to_numpy())
        count = len(wet) * len(recipe.scales)
        common = dict(
            basin_id=basin,
            method=method,
            start_date=event.index[0],
            end_date=event.index[-1],
            event_days=len(event),
        )
        sources.append(
            dict(
                **common,
                source_event_id=key,
                wet_days=len(wet),
                scenarios=count,
                scenario_days=count * len(event),
            )
        )
        if not preview:
            table, rainfall[key] = recipe.generate(key, event, wet)
            tables.append(table.assign(**common))
            forcing[key] = weather

    source_events = pd.DataFrame(sources)
    if preview:
        return source_events
    scenarios = (
        pd.concat(tables, ignore_index=True)
        .set_index("scenario_id", drop=False, verify_integrity=True)
        .rename_axis("scenario")
    )
    metadata = {
        "method": method,
        "scales": recipe.scales,
        "wet_threshold": wet_threshold,
        "warmup_length": warmup_length,
        "rain_unit": "mm/d",
        "source_events": len(source_events),
        "wet_days": int(source_events.wet_days.sum()),
        "scenarios": len(scenarios),
        "scenario_days": int(source_events.scenario_days.sum()),
    }
    return RainfallAugmentationResult(
        scenarios, rainfall, source_events, forcing, metadata
    )


def augment_rainfall(
    rain: pd.Series | pd.DataFrame,
    *,
    basin_id: str,
    source_event_id: str,
    method: str = "progressive",
    scales: Iterable[float] = DEFAULT_SCALES,
    wet_threshold: float = 0.0,
    warmup_length: int = 0,
) -> RainfallAugmentationResult:
    """Augment one training event with optional leading history.

    Supply a daily precipitation Series (mm/d) or a DataFrame containing
    rain and optional T and PET columns. The first warmup_length rows are
    history. Only the remaining days contribute to the wet-day count.
    """
    if not source_event_id or not basin_id:
        raise ValueError("Supply basin_id and source_event_id")
    if not isinstance(rain, (pd.Series, pd.DataFrame)):
        raise TypeError("Provide a daily rain Series or a forcing DataFrame")
    _check_rain_unit(rain)
    if isinstance(rain, pd.Series):
        rain = rain.to_frame("rain")
    return _process(
        [(basin_id, source_event_id, rain)],
        method,
        scales,
        wet_threshold,
        warmup_length,
    )


def augment_flood_events(
    events: FloodEventResult,
    *,
    source_event_ids: Iterable[str],
    rain: pd.Series | None = None,
    method: str = "progressive",
    scales: Iterable[float] = DEFAULT_SCALES,
    wet_threshold: float = 0.0,
    warmup_length: int = 0,
) -> RainfallAugmentationResult:
    """Augment explicitly selected daily training events in the requested order.

    Use the rain column in events.series or provide a daily Series by date.
    Source boundaries are the inclusive flood dates for either identifier.
    If requested, the full warmup must be available before each event.
    """
    frames = _selected_events(events, source_event_ids, rain, warmup_length)
    return _process(frames, method, scales, wet_threshold, warmup_length)


def preview_augmentation(
    events: FloodEventResult,
    *,
    source_event_ids: Iterable[str],
    rain: pd.Series | None = None,
    method: str = "progressive",
    scales: Iterable[float] = DEFAULT_SCALES,
    wet_threshold: float = 0.0,
    warmup_length: int = 0,
) -> pd.DataFrame:
    """Count wet days, scenarios and scenario-days without allocating matrices."""
    frames = _selected_events(events, source_event_ids, rain, warmup_length)
    return _process(frames, method, scales, wet_threshold, warmup_length, preview=True)
