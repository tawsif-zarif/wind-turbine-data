"""Wind turbine telemetry processing utilities.

This module extracts the data pipeline that previously lived only inside
``Data Filtering 2.ipynb`` into small, pure, testable functions so the core
logic (data loading, resampling, interpolation, error metrics and the
theoretical power calculation) can be unit tested and reused.
"""

from __future__ import annotations

import pandas as pd

# Physical constants used for the theoretical power calculation.
# P = 1/2 * rho * A * v^3 * C_p
DEFAULT_AIR_DENSITY = 1.2  # kg/m^3
DEFAULT_ROTOR_SWEPT_AREA = 10400.0  # m^2
DEFAULT_POWER_COEFFICIENT = 0.45  # dimensionless

DATE_COLUMN = "Date/Time"
ACTIVE_POWER_COLUMN = "LV ActivePower (kW)"
WIND_SPEED_COLUMN = "Wind Speed (m/s)"
THEORETICAL_POWER_COLUMN = "Theoretical_Power_Curve (KWh)"


def load_turbine_data(csv_path: str) -> pd.DataFrame:
    """Read raw turbine telemetry from ``csv_path``.

    Parses the ``Date/Time`` column as a day-first datetime and sets it as the
    index, mirroring the preprocessing step in the notebook.
    """
    frame = pd.read_csv(csv_path)
    return set_datetime_index(frame)


def set_datetime_index(frame: pd.DataFrame) -> pd.DataFrame:
    """Parse the ``Date/Time`` column and promote it to a datetime index."""
    if DATE_COLUMN not in frame.columns:
        raise KeyError(DATE_COLUMN)
    frame = frame.copy()
    frame[DATE_COLUMN] = pd.to_datetime(frame[DATE_COLUMN], dayfirst=True)
    return frame.set_index(DATE_COLUMN)


def resample_10min(frame: pd.DataFrame) -> pd.DataFrame:
    """Resample a datetime-indexed frame into 10-minute mean buckets."""
    return frame.resample("10min").mean()


def interpolate_missing(frame: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values with a forward linear interpolation."""
    return frame.interpolate(method="linear", limit_direction="forward", axis=0)


def compute_percentage_error(frame: pd.DataFrame) -> pd.Series:
    """Percentage error between actual active power and the theoretical curve.

    ``((actual - theoretical) / theoretical) * 100``
    """
    actual = frame[ACTIVE_POWER_COLUMN]
    theoretical = frame[THEORETICAL_POWER_COLUMN]
    return ((actual - theoretical) / theoretical) * 100


def calculate_theoretical_power(
    wind_speed,
    air_density: float = DEFAULT_AIR_DENSITY,
    rotor_swept_area: float = DEFAULT_ROTOR_SWEPT_AREA,
    power_coefficient: float = DEFAULT_POWER_COEFFICIENT,
):
    """Theoretical aerodynamic power for a given wind speed.

    Implements ``P = 1/2 * rho * A * v^3 * C_p``. ``wind_speed`` may be a
    scalar, list, numpy array or pandas Series; the return type follows the
    input (numpy array for array-like inputs).
    """
    speed = pd.Series(wind_speed) if isinstance(wind_speed, (list, tuple)) else wind_speed
    power = 0.5 * air_density * rotor_swept_area * (speed ** 3) * power_coefficient
    if isinstance(power, pd.Series):
        return power.to_numpy()
    return power


def add_calculated_power(
    frame: pd.DataFrame,
    air_density: float = DEFAULT_AIR_DENSITY,
    rotor_swept_area: float = DEFAULT_ROTOR_SWEPT_AREA,
    power_coefficient: float = DEFAULT_POWER_COEFFICIENT,
) -> pd.DataFrame:
    """Return a copy of ``frame`` with a ``Calculated Power`` column added."""
    frame = frame.copy()
    frame["Calculated Power"] = calculate_theoretical_power(
        frame[WIND_SPEED_COLUMN].to_numpy(),
        air_density=air_density,
        rotor_swept_area=rotor_swept_area,
        power_coefficient=power_coefficient,
    )
    return frame


def preprocess(csv_path: str) -> pd.DataFrame:
    """Full ingestion pipeline: load, resample, interpolate."""
    frame = load_turbine_data(csv_path)
    frame = resample_10min(frame)
    return interpolate_missing(frame)
