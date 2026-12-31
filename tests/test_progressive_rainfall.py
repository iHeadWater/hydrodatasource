"""Progressive precipitation prefixes, calendar positions and scaling rules."""

import numpy as np
import pandas as pd
import pytest

from hydrodatasource.processor import augment_rainfall


def generate(precipitation, **kwargs):
    rain = pd.Series(
        precipitation, index=pd.date_range("2000-02-26", periods=len(precipitation))
    )
    return augment_rainfall(rain, basin_id="01", source_event_id="e", **kwargs)


def test_full_length_prefixes_scale_only_retained_rain_and_keep_calendar():
    p = [0, 0.01, 0, 2.5, 0, 0, 5.0, 0]
    result = generate(p)
    assert len(result.scenarios) == 12
    for row in result.scenarios.itertuples(index=False):
        expected = np.array(p) * row.scale
        cutoff = [1, 3, 6][row.k - 1]
        expected[cutoff + 1 :] = 0
        np.testing.assert_array_equal(
            result.rainfall["e"].sel(scenario=row.scenario_id), expected
        )
        assert row.cut_index == cutoff
        assert row.cut_date == pd.Timestamp("2000-02-26") + pd.Timedelta(days=cutoff)
        assert row.m == 3
    assert result.scenarios.loc["e-K2-A67", "cut_date"] == pd.Timestamp("2000-02-29")


def test_explicit_threshold_is_strict_and_scales_keep_distinct_ids():
    result = generate([0.1, 0.2, 1], wet_threshold=0.2, scales=[0.67, 0.675, 1.0])
    assert result.scenarios.scenario_id.tolist() == [
        "e-K1-A67",
        "e-K1-A67.5",
        "e-K1-A100",
    ]
    assert result.metadata["wet_days"] == 1
    np.testing.assert_array_equal(
        result.rainfall["e"], [[0, 0, 0.67], [0, 0, 0.675], [0, 0, 1]]
    )


@pytest.mark.parametrize("scales", [[], [0.8, 0.8], [0], [-1], [np.inf], [np.nan]])
def test_reject_invalid_scales(scales):
    with pytest.raises(ValueError, match="scales"):
        generate([0, 1], scales=scales)


def test_reject_invalid_threshold():
    with pytest.raises(ValueError, match="wet_threshold"):
        generate([0, 1], wet_threshold=-1)
