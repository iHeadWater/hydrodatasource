"""Identify, describe and mark flood events in continuous observations."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha1

import numpy as np
import pandas as pd
import xarray as xr

from .baseflow_events import BaseflowParameters, identify_baseflow_events


@dataclass
class FloodEventResult:
    """One basin's inclusive event intervals, marked time series and settings."""

    events: pd.DataFrame
    series: pd.DataFrame
    metadata: dict

    def iter_events(self, warmup_length: int = 0):
        """Yield (event_id, frame) with up to warmup_length earlier steps.

        Earlier floods may be part of this event's history. Keep their
        observations but clear their labels in the returned copy only.
        """
        if not isinstance(warmup_length, int) or warmup_length < 0:
            raise ValueError("warmup_length must be a nonnegative integer")
        time = self.series.index
        for row in self.events.itertuples(index=False):
            start = time.get_loc(row.start_date)
            end = time.get_loc(row.end_date)
            frame = self.series.iloc[max(0, start - warmup_length) : end + 1].copy()
            if warmup_length:
                history = frame.index < row.start_date
                frame.loc[history, "flood_event"] = 0
                frame.loc[history, "event_id"] = None
            yield row.event_id, frame


def mark_flood_events(time: pd.DatetimeIndex, events: pd.DataFrame) -> pd.DataFrame:
    """Mark both endpoints of each event. Preserve IDs separately from the mask."""
    ids = np.full(len(time), None, dtype=object)
    starts = time.get_indexer(events["start_date"])
    ends = time.get_indexer(events["end_date"])
    for start, end, key in zip(starts, ends, events["event_id"]):
        if start < 0 or end < start:
            raise ValueError(f"Invalid event interval for {key} on the time grid")
        if any(x is not None for x in ids[start : end + 1]):
            raise ValueError(f"Overlapping flood intervals at {key}")
        ids[start : end + 1] = key
    return pd.DataFrame(
        {"flood_event": pd.notna(ids).astype("int8"), "event_id": ids}, index=time
    )


def _event_id(basin, start, end, peak, version):
    # Preserve the v2 join key for the archived event and calibration tables.
    dates = [
        t.date().isoformat() if t == t.normalize() else t.isoformat()
        for t in (start, end, peak)
    ]
    key = "|".join([basin, *dates, version])
    suffix = sha1(key.encode("utf-8"), usedforsecurity=False).hexdigest()[:10]
    return f"{basin}-{peak:%Y%m%d}-{suffix}"


def _threshold(flow, fixed, period, percentile, min_valid_days):
    if period is None:
        if fixed is not None and (not np.isfinite(fixed) or fixed < 0):
            raise ValueError("flow_threshold must be finite and nonnegative")
        return fixed, {}
    if fixed is not None:
        raise ValueError("Choose flow_threshold or threshold_period, not both")
    start, end = map(pd.Timestamp, period)
    if start > end or not 0 <= percentile <= 100 or min_valid_days < 1:
        raise ValueError("Invalid threshold_period, percentile or min_valid_days")
    reference = flow.loc[start:end].dropna()
    valid_days = reference.index.normalize().nunique()
    if valid_days < min_valid_days:
        raise ValueError(
            f"threshold_period has {valid_days} valid days, "
            f"requires at least {min_valid_days}"
        )
    return float(reference.quantile(percentile / 100, interpolation="linear")), {
        "threshold_period": (start.isoformat(), end.isoformat()),
        "percentile": percentile,
        "reference_valid_days": valid_days,
        "min_valid_days": min_valid_days,
    }


def _dmca_events(flow, rain, area, threshold, hours, *, max_window=100, rain_min=0.02):
    from .dmca_esr import rainfall_runoff_event_identify

    if rain is None or rain.isna().any() or flow.isna().any():
        raise ValueError("DMCA-ESR requires complete rain and flow series")
    if area is None or not np.isfinite(area) or area <= 0:
        raise ValueError("DMCA-ESR requires a positive basin_area in km²")
    if not isinstance(max_window, int) or max_window < 3:
        raise ValueError("DMCA max_window must be an integer of at least 3")
    largest_window = max_window if max_window % 2 else max_window - 1
    if largest_window > len(flow):
        raise ValueError("DMCA max_window must fit the series")
    if not np.isfinite(rain_min) or rain_min < 0:
        raise ValueError("rain_min must be nonnegative")
    # The single-basin API expects depths per step and thresholds in mm/h.
    limit = 0.02 if threshold is None else threshold * 3.6 / area
    native = rainfall_runoff_event_identify(
        rain,
        flow * (3.6 * hours) / area,
        rain_min=rain_min,
        max_window=max_window,
        multiple=hours,
        flow_threshold=limit,
    )
    rows = []
    for item in native.to_dict("records"):
        rows.append(
            {
                **item,
                "start_date": item["BEGINNING_FLOW"],
                "end_date": item["END_FLOW"],
                "rain_start": item["BEGINNING_RAIN"],
                "rain_end": item["END_RAIN"],
                "flags": [],
            }
        )
    return rows, {
        "method_version": "dmca_esr",
        "method_params": {"max_window": max_window, "rain_min": rain_min},
        "basin_area_km2": area,
        "flow_threshold_mm_h": limit,
        "flow_threshold": threshold if threshold is not None else limit * area / 3.6,
    }


def _observations(flow, rain, method):
    if not isinstance(flow, pd.Series) or not isinstance(flow.index, pd.DatetimeIndex):
        raise TypeError("flow must be a pandas Series with a DatetimeIndex")
    time = flow.index
    if (
        time.tz is not None
        or time.empty
        or not time.is_unique
        or not time.is_monotonic_increasing
    ):
        raise ValueError(
            "Use a nonempty, unique, increasing time index without timezone"
        )
    unit = flow.attrs.get("units", "m3/s")
    if unit in ("cfs", "ft3/s", "ft^3/s", "ft³/s"):
        # Preserve the USGS observation precision through the UKIH comparisons.
        flow = flow.astype(float) * 0.028316846592
    elif unit not in ("m3/s", "m³/s", "m^3/s", "m3 s-1"):
        raise ValueError("flow must be in m³/s or explicitly tagged as cfs")
    if rain is not None and not isinstance(rain, pd.Series):
        raise TypeError("rain must be a pandas Series")
    if rain is not None and not rain.index.equals(time):
        raise ValueError("rain and flow must have identical time coordinates")
    series = pd.DataFrame({"inflow": flow.astype(float)}).rename_axis("time")
    if rain is not None:
        series["rain"] = rain.astype(float)
    if (series < 0).any().any() or np.isinf(series.to_numpy()).any():
        raise ValueError("Use nonnegative observations and NaN for missing values")

    if method == "baseflow":
        if not time.equals(time.normalize()):
            raise ValueError("Baseflow identification requires daily observations")
        series = series.asfreq("D")
        hours = 24
    else:
        steps = time[1:] - time[:-1]
        if (
            not len(steps)
            or not (steps == steps[0]).all()
            or steps[0] % pd.Timedelta(hours=1)
        ):
            raise ValueError("DMCA-ESR requires regular, whole-hour observations")
        hours = int(steps[0] / pd.Timedelta(hours=1))
    if rain is not None:
        units = {"mm", f"mm/{hours}h"}
        if hours == 24:
            units.update(("mm/d", "mm/day", "mm/1d"))
        if hours == 1:
            units.update(("mm/h", "mm/hour"))
        if rain.attrs.get("units", "mm") not in units:
            raise ValueError("rain must be in mm per time step")
    return series, hours, unit


def identify_flood_events(
    flow: pd.Series,
    *,
    basin_id: str,
    method: str,
    rain: pd.Series | None = None,
    basin_area: float | None = None,
    flow_threshold: float | None = None,
    threshold_period: tuple | None = None,
    percentile: float = 90.0,
    min_valid_days: int = 365,
    method_params: dict | None = None,
) -> FloodEventResult:
    """Identify flood episodes for one basin on a timezone-naive time grid.

    Supply flow in m³/s (default) or tag flow.attrs['units'] as 'cfs'.
    Optional precipitation is in mm per step. All flow thresholds are in m³/s.
    For daily 'baseflow', choose a fixed threshold in m³/s or an inclusive
    reference period for the linear percentile. Missing days break the series.
    UKIH runs internally. Rain is optional and is never attributed to a flood.

    'dmca_esr' requires rain, area in km² and a regular whole-hour grid.
    With no threshold options it uses the single-basin default of 0.02 mm/h.
    Native DMCA fields are retained independently of the inclusive durations.
    """
    if method not in ("baseflow", "dmca_esr"):
        raise ValueError("method must be 'baseflow' or 'dmca_esr'")
    if basin_id is None or not str(basin_id).strip():
        raise ValueError("basin_id must be nonempty")
    basin_id = str(basin_id)
    series, hours, input_unit = _observations(flow, rain, method)
    flow = series.inflow
    threshold, reference = _threshold(
        flow, flow_threshold, threshold_period, percentile, min_valid_days
    )
    params = method_params or {}
    if method == "baseflow":
        if threshold is None:
            raise ValueError("baseflow requires flow_threshold or threshold_period")
        rows, base, info = identify_baseflow_events(
            flow, threshold, BaseflowParameters(**params)
        )
        series["baseflow"] = base
        series["quickflow"] = flow - base
        info["flow_threshold"] = threshold
    else:
        rows, info = _dmca_events(
            flow, series.get("rain"), basin_area, threshold, hours, **params
        )
    for row in rows:
        start, end = row["start_date"], row["end_date"]
        window = flow.loc[start:end]
        peak = window.idxmax()
        row.update(
            basin_id=basin_id,
            event_id=_event_id(basin_id, start, end, peak, info["method_version"]),
            method=method,
            peak_date=peak,
            peak_q=window.at[peak],
            duration_days=len(window) * hours / 24,
        )
    columns = [
        "basin_id",
        "event_id",
        "method",
        "start_date",
        "end_date",
        "peak_date",
        "peak_q",
        "duration_days",
        "rain_start",
        "rain_end",
        "n_candidate_peaks",
        "candidate_peak_dates",
        "flags",
    ]
    events = pd.DataFrame(rows)
    events = events.reindex(columns=columns + [c for c in events if c not in columns])
    for col in ("start_date", "end_date", "peak_date", "rain_start", "rain_end"):
        events[col] = pd.to_datetime(events[col])
    series = series.join(mark_flood_events(series.index, events))
    metadata = {
        "basin_id": basin_id,
        "method": method,
        "flow_unit": "m3/s",
        "input_flow_unit": input_unit,
        "step_hours": hours,
        "n_events": len(events),
        "n_missing_flow": int(flow.isna().sum()),
        **reference,
        **info,
    }
    return FloodEventResult(events, series, metadata)


def _basin_series(array, basin):
    series = array.sel(basin=basin).to_series()
    series.attrs = array.attrs
    return series


def get_flood_events(
    flow: xr.DataArray,
    *,
    method: str,
    rain: xr.DataArray | None = None,
    basin_area: xr.DataArray | xr.Dataset | None = None,
    flow_threshold: float | Mapping | None = None,
    **kwargs,
) -> dict[str, FloodEventResult]:
    """Identify events by basin label on xarray (basin, time) observations.

    Areas are in km², either a basin DataArray or the 'area' variable of a
    Dataset. Supply a common threshold, a mapping keyed by basin, or pass
    threshold_period for per-basin reference percentiles.
    """
    if isinstance(basin_area, xr.Dataset):
        basin_area = basin_area["area"]
    if basin_area is not None and basin_area.attrs.get("units", "km2") not in (
        "km2",
        "km²",
        "km^2",
    ):
        raise ValueError("basin_area must be in km²")
    for array in (flow, rain):
        if array is not None and set(array.dims) != {"time", "basin"}:
            raise ValueError("Expected time and basin dimensions")
    results = {}
    for basin in flow.basin.values:
        threshold = (
            flow_threshold[basin]
            if isinstance(flow_threshold, Mapping)
            else flow_threshold
        )
        results[str(basin)] = identify_flood_events(
            _basin_series(flow, basin),
            basin_id=str(basin),
            method=method,
            rain=None if rain is None else _basin_series(rain, basin),
            basin_area=(
                None if basin_area is None else basin_area.sel(basin=basin).item()
            ),
            flow_threshold=threshold,
            **kwargs,
        )
    return results
