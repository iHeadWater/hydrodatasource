"""Regression checks for the archived v2 turning-point and recovery rules."""

import numpy as np
import pandas as pd
import pytest

from hydrodatasource.processor.flood_events import identify_flood_events


def separate(values, **params):
    flow = pd.Series(values, index=pd.date_range("1990-01-01", periods=len(values)))
    return identify_flood_events(
        flow, basin_id="004", method="baseflow", flow_threshold=3, method_params=params
    )


def test_v2_turning_factor_selects_unscaled_anchors_and_clips():
    # 0.9 * 10 < 9.5 qualifies the second block even though its minimum is higher.
    result = separate([9.5, 15, 10, 20, 13, 19, 5, 14, 12], block_days=2)
    np.testing.assert_allclose(
        result.series.baseflow, [9.5, 10, 10, 8.75, 7.5, 6.25, 5, 5, 5]
    )
    assert result.metadata["segments_fallback"] == 0
    assert (result.series.quickflow >= 0).all()


def test_strict_inequality_and_segment_fallback():
    result = separate([9, 10, 13], block_days=1)
    assert result.series.baseflow.tolist() == [9, 9, 9]
    assert result.metadata["segments_fallback"] == 1


def test_touching_events_merge_but_adjacent_events_remain_distinct():
    one = separate([1, 1, 8, 1, 7, 1, 1])
    two = separate([1, 1, 8, 1, 1, 7, 1, 1])
    assert one.events.n_candidate_peaks.tolist() == [2]
    assert two.events.n_candidate_peaks.tolist() == [1, 1]
    assert two.events.duration_days.tolist() == [3, 3]
    assert [list(frame.inflow) for _, frame in two.iter_events()] == [
        [1, 8, 1],
        [1, 7, 1],
    ]
    assert len(separate([1, 1, 8, 1, 1, 7, 1, 1], recovery_confirm_days=3).events) == 1


def test_plateau_uses_first_max_and_rejects_weak_peaks():
    result = separate([0, 0, 7, 7, 1, 0, 0])
    assert result.events.peak_date.iloc[0] == pd.Timestamp("1990-01-03")
    assert result.events.n_candidate_peaks.iloc[0] == 1
    assert separate([5, 5, 6, 5, 5]).events.empty
    assert separate([np.nan, np.nan, np.nan]).events.empty


@pytest.mark.parametrize(
    "settings",
    [
        {"block_days": 0},
        {"recovery_confirm_days": 0},
        {"turning_factor": -0.5},
        {"peak_relief_ratio": -1},
        {"recovery_multiplier": np.nan},
    ],
)
def test_invalid_settings(settings):
    with pytest.raises(ValueError):
        separate([1, 7, 1], **settings)
