# Processor

The `processor` module contains functions for advanced processing of hydrological data. This includes spatial analysis, like calculating basin-average rainfall, and time series analysis, like identifying distinct rainfall-runoff events.

## Basin Mean Rainfall

When working with multiple rainfall gauges in a basin, you often need to calculate a single, representative rainfall value for the entire basin. The `basin_mean_rainfall.py` module provides tools for this.

- **`calculate_thiesen_polygons`**: This function generates Thiessen polygons from station locations. Each polygon represents the area that is closest to a particular station, and the area of these polygons can be used to weight the station's rainfall data.
- **`basin_mean_func`**: This is the main function for calculating the basin's mean rainfall. It can perform either a simple arithmetic average or a weighted average using the weights derived from the Thiessen polygons.

### Example Usage

```python
import geopandas as gpd
import pandas as pd
from hydrodatasource.processor.basin_mean_rainfall import calculate_thiesen_polygons, basin_mean_func

# Load station locations and basin boundary
stations_gdf = gpd.read_file("path/to/stations.shp")
basin_gdf = gpd.read_file("path/to/basin.shp")

# Load rainfall data (as a DataFrame with station IDs as columns)
# Make sure the columns are sorted alphabetically
rainfall_df = pd.read_csv("path/to/rainfall.csv", index_col="time")
rainfall_df = rainfall_df.sort_index(axis=1)

# Calculate Thiessen polygons to get station weights
weights_gdf = calculate_thiesen_polygons(stations_gdf, basin_gdf)

# Create a weights dictionary
weights_dict = {
    tuple(weights_gdf["STCD"]): weights_gdf["area_ratio"].tolist()
}

# Calculate the basin mean rainfall
mean_rainfall = basin_mean_func(rainfall_df, weights_dict=weights_dict)

print(mean_rainfall)
```

## Flood Event Identification

Use `identify_flood_events` for one basin. Supply a pandas Series indexed by
unique, increasing, timezone-naive timestamps. The default flow unit is m³/s.
Precipitation is in mm per time step and must have the same index as flow.

| Method | Required inputs | Result |
| --- | --- | --- |
| `baseflow` | Daily discharge and a fixed threshold or reference period | Complete rise and recession episodes, candidate peaks, baseflow and quickflow |
| `dmca_esr` | Regular, complete discharge and rainfall, basin area in km² | Paired rainfall and runoff intervals, including native DMCA fields |

### Daily baseflow events

The following example uses the USGS column from a CAMELS-US daily export.
For discharge already in m³/s, pass the series directly without the cfs tag.

```python
import pandas as pd
from hydrodatasource.processor import identify_flood_events

daily = pd.read_csv("03364500.csv", index_col="date", parse_dates=["date"])
flow = daily["q_cfs"].where(daily["valid_q"] == 1)
flow.attrs["units"] = "cfs"
result = identify_flood_events(
    flow,
    basin_id="03364500",
    method="baseflow",
    threshold_period=("1981-01-01", "2000-12-31"),
)
print(result.events[["event_id", "start_date", "end_date", "peak_date", "peak_q"]])
print(result.metadata["flow_threshold"])
```

The processor converts cfs to m³/s before calculating the linear 90th
percentile over the inclusive reference period. Both endpoints must be within
the flow record. The default minimum is 365 valid days within that period.
Override `percentile` or `min_valid_days` as needed. To reuse a
threshold instead, pass `flow_threshold` in m³/s and omit `threshold_period`.
Keep full precision through detection. Rounding before separation can turn an
equality into a strict inequality and change an event boundary.

The default settings follow `camels-flood-events-v2.0.0`. The processor splits
daily flow at missing dates or NaNs and runs simplified UKIH separately on
each segment. A 5-day block minimum is an anchor if 0.9 times that minimum
is strictly less than both neighboring minima. Anchors keep their original
values. Segments without anchors use their minimum and are flagged. Local
peaks must pass both the flow and relief thresholds. Two successive days
with flow at most 1.1 times baseflow plus 0.01 m³/s confirm recovery.
Overlapping intervals, including a shared boundary day, form one episode.
The earliest maximum is the primary peak.

Pass a dictionary in `method_params` to override the settings of
`BaseflowParameters` in `processor/baseflow_events.py`. Target dates must
represent daily observations at midnight. Supply the original series start to
reproduce the same block alignment. Separation uses surrounding observations,
so these are retrospective labels. For independent evaluation, determine the
threshold on training data and process splits separately.

### DMCA-ESR through the same entry point

```python
from hydrodatasource.processor import identify_flood_events

paired = identify_flood_events(
    flow.loc[:"2013-09-30"],
    basin_id="03364500",
    method="dmca_esr",
    rain=daily.loc[:"2013-09-30", "precip_mm_day"],
    basin_area=237.09,
    flow_threshold=6.427924,
)
```

The unified interface converts discharge and the threshold for the native
single-basin function. With no threshold option it uses 0.02 mm/h. Set
`method_params` to override `rain_min` (mm/h) or `max_window` (steps).
Use at least four observations. The largest requested odd window must fit
the record. Windows with no interior samples or undefined correlations are
excluded. If none remain, for example during an entirely dry record, the
result contains no events.
The separate native batch function `get_rr_events` retains its original defaults.

### Results and batch processing

- `result.events` lists inclusive dates, peak discharge (m³/s), duration
  (days) and stable event IDs. The baseflow method leaves `rain_start` and
  `rain_end` empty even when rain is supplied. DMCA keeps its original
  duration and volume fields, which use the native end-exclusive convention.
- `result.series` contains the observations, a binary `flood_event` mask and
  `event_id`. Daily baseflow results also include `baseflow` and `quickflow`.
  A single run of positive markers can cover several adjacent floods.
  Use `result.iter_events(warmup_length=365)` for separate (ID, frame)
  pairs. Each frame contains up to 365 preceding steps with their flood
  labels cleared. For `FloodEventDatasource.extract_flood_events`, supply
  the required rain and PET columns, reset the time index and pass one
  frame at a time with the same warmup length.
- `result.metadata` records the effective threshold and method parameters.
- `get_flood_events` accepts xarray arrays with `basin` and `time` dimensions.
  It returns one result per basin ID, aligns by label, and accepts a shared
  flow threshold, a mapping keyed by basin or a common reference period for
  basin-specific percentiles.

## Rainfall Augmentation

The `progressive` method operates on total daily precipitation in mm/day.
For an event with *m* days above `wet_threshold` (default 0), retain the
first *k* wet days for each *k* from 1 to *m*. Multiply those values by
each factor in `scales` and set all other event days to zero. Preserve the
dates, dry gaps and event length. There are four default factors in order,
0.67, 0.80, 1.25 and 1.50. A dry event stays in the source table with zero
scenarios. Missing precipitation is an error.

### One training event

```python
import pandas as pd
from hydrodatasource.processor import augment_rainfall

rain = pd.Series([0, 10, 20, 0, 30, 0, 0], index=pd.date_range("2001-06-01", periods=7))
one = augment_rainfall(rain, basin_id="001", source_event_id="e1")
print(one.rainfall["e1"].shape)  # (12, 7)
print(one.rainfall["e1"].sel(scenario="e1-K2-A125").values)
# [0, 12.5, 25, 0, 0, 0, 0]
```

The single-event input can also be a daily DataFrame with `rain`, `T`
(temperature) and `PET` (potential evapotranspiration). If it includes
leading history, set `warmup_length` to the number of history rows. Only
the remaining days are eligible for perturbation.

### Selected events from a flood catalogue

Pass the result from either daily identification method. Use the training
manifest for the same basin and split. The caller chooses eligible IDs,
so keep validation and test floods out of this list. The flood intervals
define the augmented windows, including the end day. An independently
identified DMCA rainfall window does not change those dates.

```python
from hydrodatasource.processor import augment_flood_events, preview_augmentation

# result and daily come from the daily baseflow example above.
training = pd.read_csv("events.csv", dtype={"sid": str})
train_ids = training.loc[training.sid == "03364500", "event_id"].tolist()
options = dict(
    source_event_ids=train_ids,
    rain=daily["precip_mm_day"],
    warmup_length=365,
)
plan = preview_augmentation(result, **options)
print(plan[["scenarios", "scenario_days"]].sum())
augmented = augment_flood_events(result, **options)
print(augmented.metadata)
```

Skip the separate rain argument if `result.series` already includes `rain`.
For batch processing, history comes from the continuous series preceding
each event. The full requested history must exist. The preflight reads only
the selected windows and counts scenarios without building their matrices.

- `source_events` has the same per-event counts as the preview.
- `scenarios` records the parent ID, range, wet-day count, scale, cutoff
  (zero-based within the flood), first removed wet date and totals in mm.
  IDs preserve the source, *k* and percentage scale. Keep the configuration
  with each result when comparing different wet-day thresholds.
- `rainfall[event_id]` is a separate xarray DataArray named `P_aug` with
  dimensions `scenario` and `time`. Different event lengths need no padding.
- `scenario_forcing(scenario_id)` returns one weather frame with the original
  warmup and any supplied `T` and `PET`. Observed discharge is excluded.
  Generating a runoff target requires a separate hydrological simulation.

## Native DMCA-ESR

The `dmca_esr.py` module implements the DMCA-ESR method for identifying and separating individual rainfall-runoff events from continuous time series data. This is crucial for event-based hydrological modeling and analysis.

- **`get_rr_events`**: This is the primary function to use. It takes rainfall and streamflow data (as xarray DataArrays) and returns a dictionary where each key is a basin ID and the value is a pandas DataFrame listing the identified events.

### Example Usage

```python
import xarray as xr
from hydrodatasource.processor.dmca_esr import get_rr_events

# Assume 'rain_da' and 'flow_da' are xarray DataArrays with dimensions ('time', 'basin')
# and 'basin_area' is an xarray Dataset with the area for each basin.
rain_da = xr.open_dataset("path/to/rain.nc")["precipitation"]
flow_da = xr.open_dataset("path/to/flow.nc")["streamflow"]
basin_area = xr.open_dataset("path/to/attributes.nc")["area"]

# Identify rainfall-runoff events
rr_events = get_rr_events(rain_da, flow_da, basin_area)

# Print the events for a specific basin
for basin_id, events_df in rr_events.items():
    print(f"Events for basin {basin_id}:")
    print(events_df)
```
