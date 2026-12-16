"""Daily agroclimatic descriptors, following the original study equations."""
import numpy as np
import pandas as pd


def calculatePhotoperiodHours(latitude, dayOfYear):
    """Geometric daylength (h), using a 365-day denominator as in the study."""
    if not np.isfinite(latitude) or not -90 <= latitude <= 90:
        raise ValueError("Invalid latitude.")
    latitudeRadians = np.radians(latitude)
    solarDeclination = 0.409 * np.sin(2 * np.pi * np.asarray(dayOfYear, dtype=float) / 365 - 1.39)
    sunsetHourAngle = np.arccos(np.clip(-np.tan(latitudeRadians) * np.tan(solarDeclination), -1, 1))
    return 24 / np.pi * sunsetHourAngle


def calculateAgroclimaticVariables(weatherData, latitude, baseTemperature=0.0, epsilon=1e-6):
    """Add daily descriptors and cumulative sums from the first available day.

    Input radiation is MJ m-2 d-1; precipitation is mm d-1.
    No clipping, interpolation or standardization is performed here.
    """
    if not np.isfinite(baseTemperature) or not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Invalid thermal parameters.")
    result = weatherData.copy()
    result['date'] = pd.to_datetime(result['date'], errors='raise')
    result = result.sort_values('date').reset_index(drop=True)
    if result.empty or result['date'].isna().any() or result['date'].duplicated().any():
        raise ValueError("Expected nonempty, unique daily dates.")
    for column in ('meanTemperature', 'precipitation', 'solarRadiation'):
        result[column] = pd.to_numeric(result[column], errors='raise').astype('float64')
        if not np.isfinite(result[column]).all():
            raise ValueError(f"Missing or nonfinite values in {column}.")
    if (result[['precipitation', 'solarRadiation']] < 0).any().any():
        raise ValueError("Negative precipitation or solar radiation.")
    result['dayOfYear'] = result['date'].dt.dayofyear.astype('int32')
    result['photoperiodHours'] = calculatePhotoperiodHours(latitude, result['dayOfYear'])
    thermalExcess = result['meanTemperature'] - baseTemperature
    result['growingDegreeDays'] = np.maximum(thermalExcess, 0.0)
    result['cumulativeGrowingDegreeDays'] = result['growingDegreeDays'].cumsum()
    result['cumulativePrecipitation'] = result['precipitation'].cumsum()
    result['photothermalQuotient'] = result['solarRadiation'] / np.maximum(thermalExcess, epsilon)
    result['photoperiodThermalProduct'] = result['photoperiodHours'] * result['growingDegreeDays']
    return result
