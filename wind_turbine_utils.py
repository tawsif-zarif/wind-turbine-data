"""Shared utilities for wind turbine SCADA data analysis.

This module centralises the data-loading, computation and comparison logic that
was previously duplicated inline throughout ``Data Filtering 2.ipynb``. Keeping
these routines (and the physical constants they rely on) in one place avoids
repeating the same idioms and magic numbers across notebook cells.
"""

import numpy as np
import pandas as pd

# Physical constants used by the theoretical power calculation
# (P = 1/2 * rho * A * v^3 * C_p).
AIR_DENSITY = 1.2         # rho, air density in kg/m^3
ROTOR_SWEPT_AREA = 10400  # A, rotor swept area in m^2
POWER_COEFFICIENT = 0.45  # C_p, power coefficient (dimensionless)


def load_turbine_data(path, datetime_col="Date/Time", resample_interval="10min"):
    """Load raw turbine telemetry and apply the standard preprocessing pipeline.

    Reads the CSV, parses the datetime column (day-first), sets it as the index
    and, when ``resample_interval`` is given, resamples to the mean over that
    interval.
    """
    df = pd.read_csv(path)
    df[datetime_col] = pd.to_datetime(df[datetime_col], dayfirst=True)
    df = df.set_index(datetime_col)
    if resample_interval:
        df = df.resample(resample_interval).mean()
    return df


def column_to_array(df, column):
    """Return a DataFrame column as a NumPy array."""
    return df[column].to_numpy()


def theoretical_power(
    wind_speed,
    air_density=AIR_DENSITY,
    swept_area=ROTOR_SWEPT_AREA,
    power_coefficient=POWER_COEFFICIENT,
):
    """Compute theoretical power output from wind speed.

    Implements ``P = 1/2 * rho * A * v^3 * C_p``.
    """
    wind_speed = np.asarray(wind_speed)
    return 0.5 * air_density * swept_area * wind_speed ** 3 * power_coefficient


def percentage_error(actual, theoretical):
    """Percentage error of ``actual`` relative to ``theoretical``."""
    actual = np.asarray(actual, dtype=float)
    theoretical = np.asarray(theoretical, dtype=float)
    return (actual - theoretical) / theoretical * 100


def difference(a, b):
    """Element-wise difference ``a - b`` as a NumPy array."""
    return np.subtract(a, b)
