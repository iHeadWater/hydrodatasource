"""Public rainfall augmentation calls using daily, independent training events."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from hydrodatasource.processor import (
    augment_flood_events,
    augment_rainfall,
    identify_flood_events,
    preview_augmentation,
)


def daily(values):
    return pd.Series(values, index=pd.date_range("1998-01-01", periods=len(values)))


def test_single_event_preserves_dry_gaps_and_archive_order():
    rain = daily([0, 10, 20, 0, 30, 0, 0])
    result = augment_rainfall(rain, basin_id="001", source_event_id="train")
    scenarios = result.scenarios
    assert scenarios.scenario_id.tolist() == [
        f"train-K{k}-A{a}" for k in [1, 2, 3] for a in [67, 80, 125, 150]
    ]
    p = result.rainfall["train"]
    assert isinstance(p, xr.DataArray)
    assert p.name == "P_aug" and p.dims == ("scenario", "time")
    assert p.shape == (12, 7)
    assert p.scenario.values.tolist() == scenarios.scenario_id.tolist()
    np.testing.assert_array_equal(p.time, rain.index)
    np.testing.assert_array_equal(
        p.sel(scenario="train-K2-A125"), [0, 12.5, 25, 0, 0, 0, 0]
    )
    np.testing.assert_array_equal(p.sel(scenario="train-K3-A80"), rain * 0.8)
    assert scenarios.scenario_type.tolist() == ["cut_scale"] * 8 + ["scale_only"] * 4
    assert scenarios.cut_index.tolist() == [1] * 4 + [2] * 4 + [4] * 4
    assert scenarios.cut_date.iloc[4] == rain.index[2]
    assert scenarios.first_removed_date.iloc[4] == rain.index[4]
    assert scenarios.first_removed_date.iloc[-4:].isna().all()
    assert scenarios.original_total.eq(60).all()
    assert scenarios.retained_total.iloc[4] == 30
    assert scenarios.augmented_total.iloc[6] == 37.5


def test_selected_events_only_with_adjacent_floods_and_warmup():
    q = daily([1, 1, 8, 1, 1, 7, 1, 1, 1, 1, 8, 1, 1])
    rain = daily([60, 2, 4, 3, 0, 5, 1, 0, 1, np.nan, 5, 0, 1])
    floods = identify_flood_events(
        q, basin_id="001", method="baseflow", flow_threshold=5, rain=rain
    )
    floods.series["T"] = np.arange(len(q))
    floods.series["PET"] = 1.2
    orig = floods.series.copy(deep=True)
    first, second, unused = floods.events.event_id
    opts = dict(source_event_ids=[first, second], warmup_length=1)
    preview = preview_augmentation(floods, **opts)
    result = augment_flood_events(floods, **opts)
    pd.testing.assert_frame_equal(result.source_events, preview)
    assert preview.wet_days.tolist() == [3, 2]
    assert preview.scenarios.tolist() == [12, 8]
    assert result.metadata["scenario_days"] == 60
    assert unused not in result.rainfall
    assert result.rainfall[second].shape == (8, 3)
    modified = result.scenario_forcing(f"{second}-K1-A150")
    assert modified.rain.tolist() == [3, 0, 7.5, 0]
    assert "inflow" not in modified
    pd.testing.assert_frame_equal(modified[["T", "PET"]], orig.iloc[3:7][["T", "PET"]])
    pd.testing.assert_frame_equal(orig, floods.series)


def test_external_rain_and_different_event_lengths():
    q = daily([1, 1, 9, 1, 1, 1, 7, 2, 2, 1, 1])
    floods = identify_flood_events(
        q, basin_id="01", method="baseflow", flow_threshold=4
    )
    a, b = floods.events.event_id
    with pytest.raises(ValueError, match="rain"):
        augment_flood_events(floods, source_event_ids=[a])
    result = augment_flood_events(
        floods, rain=q * 0 + 1, source_event_ids=[a, b], scales=[1.1]
    )
    assert result.rainfall[a].shape == (3, 3)
    assert result.rainfall[b].shape == (5, 5)
    assert result.metadata["scenario_days"] == 34
    with pytest.raises(ValueError, match="warmup"):
        augment_flood_events(floods, rain=q, source_event_ids=[a], warmup_length=2)
    for ids in ([a, a], ["not-available"], []):
        with pytest.raises(ValueError, match="source_event_ids"):
            preview_augmentation(floods, rain=q, source_event_ids=ids)


def test_dry_event_produces_no_training_scenarios_even_with_wet_history():
    result = augment_rainfall(
        daily([20, 0, 0, 0]), basin_id="001", source_event_id="e", warmup_length=1
    )
    assert result.source_events.scenarios.tolist() == [0]
    assert result.scenarios.empty and "scenario_id" in result.scenarios
    assert result.rainfall["e"].shape == (0, 3)
    assert result.metadata["scenario_days"] == 0


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1])
def test_invalid_observations_cannot_become_dry_days(bad):
    with pytest.raises(ValueError, match="rain"):
        augment_rainfall(daily([2, bad, 3]), basin_id="01", source_event_id="e")


def test_invalid_time_and_unsupported_method():
    opts = dict(basin_id="01", source_event_id="e")
    with pytest.raises(ValueError, match="daily"):
        augment_rainfall(daily([1, 2, 3]).iloc[[0, 2]], **opts)
    with pytest.raises(ValueError, match="method"):
        augment_rainfall(daily([1, 2, 3]), method="other", **opts)
    rain = daily([1, 2, 3])
    rain.attrs["units"] = "mm/h"
    with pytest.raises(ValueError, match="mm"):
        augment_rainfall(rain, **opts)


def test_prepared_event_weather_is_not_overwritten_or_used_as_labels():
    weather = pd.DataFrame({"rain": daily([12, 2, 1]), "PET": 2, "T": -3, "inflow": 20})
    original = weather.copy()
    result = augment_rainfall(
        weather, basin_id="001", source_event_id="storm", warmup_length=1
    )
    generated = result.scenario_forcing("storm-K1-A150")
    assert generated.rain.tolist() == [12, 3, 0]
    assert set(generated.columns) == {"rain", "PET", "T"}
    pd.testing.assert_frame_equal(original, weather)
    assert result.scenarios.iloc[0].start_date == weather.index[1]
    with pytest.raises(ValueError, match="warmup"):
        augment_rainfall(
            weather, basin_id="001", source_event_id="storm", warmup_length=3
        )


def test_preview_uses_explicit_order_without_creating_rainfall_matrices(monkeypatch):
    from hydrodatasource.processor.progressive_rainfall import ProgressiveRainfall

    def unexpected(*args):
        pytest.fail("Preview must not generate rainfall")

    monkeypatch.setattr(ProgressiveRainfall, "generate", unexpected)
    q = daily([1, 1, 8, 1, 1, 7, 1, 1])
    floods = identify_flood_events(
        q, basin_id="001", method="baseflow", flow_threshold=5, rain=q
    )
    a, b = floods.events.event_id
    plan = preview_augmentation(floods, source_event_ids=[b, a], scales=[1.5])
    assert plan.source_event_id.tolist() == [b, a]
    assert plan.scenarios.tolist() == [3, 3]
