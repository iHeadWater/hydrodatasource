"""Public flood identification API, with no project data or model runs."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from hydrodatasource.processor import (
    get_flood_events,
    identify_flood_events,
    mark_flood_events,
)


def daily(values):
    return pd.Series(values, index=pd.date_range("2000-01-01", periods=len(values)))


def test_direct_call_keeps_multipeak_episode_and_does_not_attribute_rain():
    q = daily([1, 1, 2, 9, 3, 2, 9, 2, 1, 1])
    result = identify_flood_events(
        q, basin_id="001", method="baseflow", flow_threshold=5, rain=q * 2
    )
    assert len(result.events) == 1
    event = result.events.iloc[0]
    assert event.basin_id == "001"
    assert (event.start_date, event.end_date) == (q.index[1], q.index[8])
    assert event.peak_date == q.index[3] and event.peak_q == 9
    assert event.candidate_peak_dates == [q.index[3], q.index[6]]
    assert event.n_candidate_peaks == 2 and "multi_peak" in event["flags"]
    assert event.duration_days == 8
    assert pd.isna(event.rain_start) and pd.isna(event.rain_end)
    assert result.series.flood_event.tolist() == [0] + [1] * 8 + [0]
    assert result.series.event_id.iloc[1:9].eq(event.event_id).all()
    assert result.series.baseflow.eq(1).all()
    assert result.metadata["segments_fallback"] == 1
    np.testing.assert_allclose(result.series.quickflow, q - 1)


def test_percentile_reference_does_not_include_later_peaks():
    q = daily([1, 1, 2, 4, 1, 1, 1, 50, 1, 1])
    period = (q.index[0], q.index[4])
    result = identify_flood_events(
        q, basin_id="001", method="baseflow", threshold_period=period, min_valid_days=5
    )
    assert result.metadata["flow_threshold"] == pytest.approx(3.2)
    assert result.metadata["reference_valid_days"] == 5
    assert result.events.peak_q.tolist() == [4, 50]
    with pytest.raises(ValueError, match="valid"):
        identify_flood_events(
            q, basin_id="001", method="baseflow", threshold_period=period
        )


@pytest.mark.parametrize(
    "period",
    [("1999-12-31", "2000-01-05"), ("2000-01-01", "2000-01-06")],
)
def test_threshold_period_must_fit_even_when_enough_days_are_valid(period):
    q = daily([1, 1, 8, 1, 1])
    with pytest.raises(ValueError, match="threshold_period.*coverage"):
        identify_flood_events(
            q,
            basin_id="001",
            method="baseflow",
            threshold_period=period,
            min_valid_days=5,
        )
    full = identify_flood_events(
        q,
        basin_id="001",
        method="baseflow",
        threshold_period=(q.index[0], q.index[-1]),
        min_valid_days=5,
    )
    assert full.metadata["reference_valid_days"] == 5


def test_cfs_is_converted_before_comparing_turning_points_without_rounding():
    q = daily([27.0, 30.0, 60.0])
    q.attrs["units"] = "cfs"
    result = identify_flood_events(
        q,
        basin_id="001",
        method="baseflow",
        flow_threshold=1,
        method_params={"block_days": 1},
    )
    # 0.9 * 30 equals 27. Rounding to six decimals before the test would
    # incorrectly turn the middle point into an anchor.
    assert result.metadata["segments_fallback"] == 1
    np.testing.assert_array_equal(result.series.inflow, q * 0.028316846592)
    assert result.events.peak_q.iloc[0] == 60 * 0.028316846592


def test_gap_breaks_separation_and_never_interpolates_across_missing_day():
    q = daily([1, 1, 7, 3, np.nan, 2, 8, 2, 2])
    opts = dict(basin_id="01", method="baseflow", flow_threshold=5)
    result = identify_flood_events(q, **opts)
    omitted = identify_flood_events(q.dropna(), **opts)
    pd.testing.assert_frame_equal(result.events, omitted.events)
    assert result.events.start_date.tolist() == [q.index[1], q.index[5]]
    assert result.events.end_date.tolist() == [q.index[3], q.index[7]]
    assert np.isnan(result.series.baseflow.iloc[4])
    assert result.series.flood_event.iloc[4] == 0
    assert result.series.baseflow.iloc[5] == 2
    assert len(set(result.events.event_id)) == 2


def test_basin_batch_is_label_aligned_and_no_peak_has_empty_schema():
    q = daily([1, 1, 8, 1, 1])
    flow = xr.DataArray(
        np.stack([q, q]),
        dims=("basin", "time"),
        coords={"basin": ["001", "002"], "time": q.index},
    )
    flow.attrs["units"] = "m^3/s"
    result = get_flood_events(
        flow.transpose(), method="baseflow", flow_threshold={"002": 10, "001": 6}
    )
    assert len(result["001"].events) == 1
    assert result["002"].events.empty
    assert result["002"].series.flood_event.sum() == 0
    assert result["001"].events.columns.equals(result["002"].events.columns)
    assert result["001"].events.event_id.iloc[0].startswith("001-")


def test_markers_retain_ids_for_adjacent_events():
    t = daily([0] * 5).index
    events = pd.DataFrame(
        {"event_id": ["a", "b"], "start_date": t[[0, 2]], "end_date": t[[1, 3]]}
    )
    marked = mark_flood_events(t, events)
    assert marked.event_id.iloc[:4].tolist() == ["a", "a", "b", "b"]
    assert marked.flood_event.tolist() == [1, 1, 1, 1, 0]


def test_reject_incompatible_inputs():
    q = daily([1, 1, 7, 1, 1])
    with pytest.raises(TypeError, match="Series"):
        identify_flood_events([1, 2, 3], basin_id="01", method="baseflow")
    with pytest.raises(ValueError, match="method"):
        identify_flood_events(q, basin_id="01", method="unknown")
    with pytest.raises(ValueError, match="rain"):
        identify_flood_events(q, basin_id="01", method="dmca_esr")
    with pytest.raises(ValueError, match="threshold"):
        identify_flood_events(q, basin_id="01", method="baseflow")
    with pytest.raises(ValueError, match="daily"):
        identify_flood_events(
            q.asfreq("3h"), basin_id="01", method="baseflow", flow_threshold=1
        )


def test_dmca_matches_native_single_basin_and_preserves_original_fields():
    from hydrodatasource.processor.dmca_esr import rainfall_runoff_event_identify

    rain = daily(np.tile([0, 0, 0, 5, 25, 7, 2, 0, 0, 0, 0, 0, 0, 0, 0], 20))
    flow = daily(np.tile([1, 1, 1, 1, 2, 7, 4, 3, 2, 1, 1, 1, 1, 1, 1], 20))
    result = identify_flood_events(
        flow,
        basin_id="001",
        method="dmca_esr",
        rain=rain,
        basin_area=100,
        flow_threshold=2,
    )
    native = rainfall_runoff_event_identify(
        rain, flow * 86.4 / 100, flow_threshold=2 * 3.6 / 100
    )
    assert not native.empty
    pd.testing.assert_frame_equal(
        result.events[native.columns], native.reset_index(drop=True)
    )
    assert result.events.start_date.equals(native.BEGINNING_FLOW.reset_index(drop=True))
    assert result.events.rain_start.equals(native.BEGINNING_RAIN.reset_index(drop=True))
    assert result.events.peak_q.eq(7).all()
    assert result.metadata["flow_threshold_mm_h"] == pytest.approx(0.072)


def test_dmca_rejects_an_empty_correlation_window():
    from hydrodatasource.processor.dmca_esr import rainfall_runoff_event_identify

    q = daily([1, 2, 1])
    with pytest.raises(ValueError, match="DMCA"):
        identify_flood_events(
            q,
            basin_id="001",
            method="dmca_esr",
            rain=q,
            basin_area=10,
            method_params={"max_window": 3},
        )
    with pytest.raises(ValueError, match="DMCA"):
        rainfall_runoff_event_identify(q, q, max_window=3)


@pytest.mark.parametrize("values", [[0, 0, 1, 0, 0, 1], [0, 0, 1, 0, 0]])
def test_dmca_ignores_zero_variance_or_empty_larger_window(values):
    from hydrodatasource.processor.dmca_esr import (
        step1_step2_tr_and_fluctuations_timeseries,
    )

    # The 3-step window is valid. The 5-step window has either zero variance
    # or no interior samples. Neither should win the minimum correlation.
    x = np.array(values, dtype=float)
    tr, *fluctuations = step1_step2_tr_and_fluctuations_timeseries(x, x, 0.02, 5)
    assert tr == 1
    assert np.isfinite(fluctuations).all()


@pytest.mark.parametrize("dry", ["rain", "flow", "both"])
def test_dry_dmca_series_has_no_events(dry):
    from hydrodatasource.processor.dmca_esr import (
        step1_step2_tr_and_fluctuations_timeseries,
    )

    signal = daily(np.arange(110) % 5)
    rain = signal if dry == "flow" else signal * 0
    flow = signal if dry == "rain" else signal * 0
    assert (
        step1_step2_tr_and_fluctuations_timeseries(
            rain.to_numpy(), flow.to_numpy(), 0.02, 100
        )
        is None
    )
    result = identify_flood_events(
        flow, basin_id="001", method="dmca_esr", rain=rain, basin_area=10
    )
    assert result.events.empty
    assert result.series.flood_event.sum() == 0


def test_all_units_and_period_options_are_explicit():
    q = daily([1, 1, 8, 1, 1])
    opts = dict(basin_id="001", method="baseflow", flow_threshold=3)
    with pytest.raises(ValueError, match="threshold"):
        identify_flood_events(q, **opts, threshold_period=(q.index[0], q.index[-1]))
    with pytest.raises(ValueError, match="time"):
        identify_flood_events(q, **opts, rain=q.iloc[:-1])
    with pytest.raises(ValueError, match="unique"):
        identify_flood_events(pd.concat([q, q]), **opts)
    q.attrs["units"] = "mm/d"
    with pytest.raises(ValueError, match="m³/s"):
        identify_flood_events(q, **opts)


def test_iter_events_retains_adjacent_boundaries_for_existing_reader(tmp_path):
    from hydrodatasource.reader.floodevent import FloodEventDatasource

    (tmp_path / "attributes").mkdir()
    (tmp_path / "timeseries" / "1D").mkdir(parents=True)
    pd.DataFrame({"basin_id": ["001"], "area": [10]}).to_csv(
        tmp_path / "attributes" / "attributes.csv", index=False
    )
    reader = FloodEventDatasource(uri=str(tmp_path), time_unit=["1D"], warmup_length=1)
    q = daily([1, 1, 8, 1, 1, 7, 1, 1])
    result = identify_flood_events(
        q, basin_id="001", method="baseflow", rain=q * 2, flow_threshold=3
    )
    result.series["ES"] = 1.0
    extracted = []
    for key, event in result.iter_events(warmup_length=1):
        assert event.flood_event.tolist() == [0, 1, 1, 1]
        assert event.event_id.iloc[1] == key
        extracted.extend(reader.extract_flood_events(event.reset_index()))
    assert [item["peak_obs"] for item in extracted] == [8, 7]
    assert result.series.flood_event.sum() == 6
