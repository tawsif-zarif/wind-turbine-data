"""Unit tests for :mod:`turbine_analysis`."""

import os

import numpy as np
import pandas as pd
import pytest

import turbine_analysis as ta


@pytest.fixture
def raw_frame():
    """A small raw frame mimicking the T1.csv schema (unindexed)."""
    return pd.DataFrame(
        {
            ta.DATE_COLUMN: [
                "01 01 2018 00:00",
                "01 01 2018 00:10",
                "02 01 2018 00:00",
            ],
            ta.ACTIVE_POWER_COLUMN: [380.0, 450.0, 500.0],
            ta.WIND_SPEED_COLUMN: [5.0, 6.0, 7.0],
            ta.THEORETICAL_POWER_COLUMN: [400.0, 500.0, 600.0],
            "Wind Direction (\u00b0)": [260.0, 268.0, 270.0],
        }
    )


def test_set_datetime_index_parses_dayfirst(raw_frame):
    result = ta.set_datetime_index(raw_frame)
    assert isinstance(result.index, pd.DatetimeIndex)
    assert ta.DATE_COLUMN not in result.columns
    # "01 01 2018" is 1 Jan 2018 when parsed day-first.
    assert result.index[0] == pd.Timestamp("2018-01-01 00:00:00")
    assert result.index[1] == pd.Timestamp("2018-01-01 00:10:00")


def test_set_datetime_index_does_not_mutate_input(raw_frame):
    original = raw_frame.copy()
    ta.set_datetime_index(raw_frame)
    pd.testing.assert_frame_equal(raw_frame, original)


def test_set_datetime_index_missing_column_raises():
    frame = pd.DataFrame({"foo": [1, 2]})
    with pytest.raises(KeyError):
        ta.set_datetime_index(frame)


def test_resample_10min_buckets_and_means(raw_frame):
    indexed = ta.set_datetime_index(raw_frame)
    resampled = ta.resample_10min(indexed)
    # 00:00 and 00:10 on Jan 1 remain distinct 10-min buckets; from 00:10 to
    # the next reading on Jan 2 there are many empty buckets -> NaN.
    assert resampled.loc["2018-01-01 00:00:00", ta.ACTIVE_POWER_COLUMN] == 380.0
    assert resampled.loc["2018-01-01 00:10:00", ta.ACTIVE_POWER_COLUMN] == 450.0
    assert np.isnan(resampled.loc["2018-01-01 00:20:00", ta.ACTIVE_POWER_COLUMN])


def test_resample_10min_averages_within_bucket():
    frame = pd.DataFrame(
        {
            ta.DATE_COLUMN: ["01 01 2018 00:00", "01 01 2018 00:05"],
            ta.ACTIVE_POWER_COLUMN: [100.0, 200.0],
        }
    )
    indexed = ta.set_datetime_index(frame)
    resampled = ta.resample_10min(indexed)
    assert resampled.loc["2018-01-01 00:00:00", ta.ACTIVE_POWER_COLUMN] == 150.0


def test_interpolate_missing_fills_gaps():
    idx = pd.date_range("2018-01-01", periods=3, freq="10min")
    frame = pd.DataFrame({"x": [1.0, np.nan, 3.0]}, index=idx)
    result = ta.interpolate_missing(frame)
    assert result["x"].tolist() == [1.0, 2.0, 3.0]


def test_interpolate_missing_forward_only_leaves_leading_nan():
    idx = pd.date_range("2018-01-01", periods=3, freq="10min")
    frame = pd.DataFrame({"x": [np.nan, 2.0, 3.0]}, index=idx)
    result = ta.interpolate_missing(frame)
    assert np.isnan(result["x"].iloc[0])


def test_compute_percentage_error():
    frame = pd.DataFrame(
        {
            ta.ACTIVE_POWER_COLUMN: [110.0, 90.0, 200.0],
            ta.THEORETICAL_POWER_COLUMN: [100.0, 100.0, 100.0],
        }
    )
    result = ta.compute_percentage_error(frame)
    assert result.tolist() == [10.0, -10.0, 100.0]


def test_calculate_theoretical_power_scalar():
    # 0.5 * 1.2 * 10400 * 2^3 * 0.45 = 22464
    assert ta.calculate_theoretical_power(2.0) == pytest.approx(22464.0)


def test_calculate_theoretical_power_zero_speed():
    assert ta.calculate_theoretical_power(0.0) == 0.0


def test_calculate_theoretical_power_array():
    result = ta.calculate_theoretical_power(np.array([0.0, 1.0, 2.0]))
    expected = 0.5 * 1.2 * 10400 * np.array([0.0, 1.0, 8.0]) * 0.45
    np.testing.assert_allclose(result, expected)


def test_calculate_theoretical_power_list_returns_array():
    result = ta.calculate_theoretical_power([1.0, 2.0])
    assert isinstance(result, np.ndarray)
    np.testing.assert_allclose(result, ta.calculate_theoretical_power(np.array([1.0, 2.0])))


def test_calculate_theoretical_power_custom_constants():
    # With all-1 constants and cp adjustable: 0.5 * 1 * 1 * v^3 * 1
    result = ta.calculate_theoretical_power(
        2.0, air_density=1.0, rotor_swept_area=1.0, power_coefficient=1.0
    )
    assert result == pytest.approx(0.5 * 8)


def test_calculate_theoretical_power_scales_with_cube():
    single = ta.calculate_theoretical_power(2.0)
    double = ta.calculate_theoretical_power(4.0)
    assert double == pytest.approx(single * 8)


def test_add_calculated_power():
    idx = pd.date_range("2018-01-01", periods=2, freq="10min")
    frame = pd.DataFrame({ta.WIND_SPEED_COLUMN: [2.0, 4.0]}, index=idx)
    result = ta.add_calculated_power(frame)
    assert "Calculated Power" in result.columns
    assert result["Calculated Power"].iloc[0] == pytest.approx(22464.0)
    # Original frame is not mutated.
    assert "Calculated Power" not in frame.columns


def _write_csv(tmp_path, rows):
    path = os.path.join(tmp_path, "sample.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_load_turbine_data_roundtrip(tmp_path, raw_frame):
    path = _write_csv(tmp_path, raw_frame)
    loaded = ta.load_turbine_data(path)
    assert isinstance(loaded.index, pd.DatetimeIndex)
    assert loaded.index[0] == pd.Timestamp("2018-01-01 00:00:00")
    assert ta.ACTIVE_POWER_COLUMN in loaded.columns


def test_preprocess_pipeline(tmp_path):
    rows = {
        ta.DATE_COLUMN: [
            "01 01 2018 00:00",
            "01 01 2018 00:10",
            "01 01 2018 00:20",
        ],
        ta.WIND_SPEED_COLUMN: [5.0, np.nan, 7.0],
    }
    path = _write_csv(tmp_path, rows)
    result = ta.preprocess(path)
    assert isinstance(result.index, pd.DatetimeIndex)
    # Gap at 00:10 is linearly interpolated between 5 and 7.
    assert result.loc["2018-01-01 00:10:00", ta.WIND_SPEED_COLUMN] == pytest.approx(6.0)
