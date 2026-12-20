"""Daily incident solar radiation from NASA POWER and a historical calendar-day mean."""

from importlib import import_module
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm.auto import tqdm


def download(latitude, longitude, start, end):
    """Reuse Module 1 HTTP retries. Only historical solar radiation is requested.

    Missing historical values are retained because the climatology averages available
    calendar days across the requested period. Missing current-season data are errors.
    """
    request = import_module(
        "1_Satellite_data_acquisition.src.weatherDataDownload"
    ).requestPowerJson
    payload = request(
        "https://power.larc.nasa.gov/api/temporal/daily/point",
        dict(
            parameters="ALLSKY_SFC_SW_DWN",
            community="AG",
            latitude=latitude,
            longitude=longitude,
            start=f"{start:%Y%m%d}",
            end=f"{end:%Y%m%d}",
            format="JSON",
        ),
        timeoutSeconds=120,
    )
    values = payload["properties"]["parameter"]["ALLSKY_SFC_SW_DWN"]
    dates = pd.date_range(start, end)
    rs = pd.to_numeric(
        pd.Series([values.get(k) for k in dates.strftime("%Y%m%d")]), errors="coerce"
    )
    rs = rs.replace(
        [float(payload.get("header", {}).get("fill_value", -999)), -999], np.nan
    )
    return pd.DataFrame(dict(date=dates, solarRadiation=rs))


def gridKey(row, step):
    return tuple(
        float(np.round(value / step) * step) for value in (row.Latitude, row.Longitude)
    )


def history(latitude, longitude, years, cache, legacyCache, online):
    start, end = years
    filename = f"rad_hist_{latitude:+07.2f}_{longitude:+08.2f}_{start}_{end}.parquet"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / filename
    if (
        not path.exists()
        and legacyCache is not None
        and (legacyCache / filename).exists()
    ):
        path = legacyCache / filename
    if path.exists():
        frame = pd.read_parquet(path).rename(
            columns={"fecha": "date", "radiacion": "solarRadiation"}
        )
        source = str(path)
    else:
        if not online:
            raise FileNotFoundError(f"Historical radiation cache missing: {path}")
        # Try the full interval; use five-year chunks if the request is too large.
        try:
            frame = download(
                latitude,
                longitude,
                pd.Timestamp(start, 1, 1),
                pd.Timestamp(end, 12, 31),
            )
        except RuntimeError:
            frame = pd.concat(
                [
                    download(
                        latitude,
                        longitude,
                        pd.Timestamp(y, 1, 1),
                        pd.Timestamp(min(y + 4, end), 12, 31),
                    )
                    for y in range(start, end + 1, 5)
                ],
                ignore_index=True,
            )
        source = "NASA POWER"
    frame = frame[["date", "solarRadiation"]].copy()
    frame.date = pd.to_datetime(frame.date).dt.normalize()
    if (
        frame.date.duplicated().any()
        or not frame.date.dt.year.between(start, end).all()
    ):
        raise ValueError(f"Invalid historical dates for {(latitude,longitude)}")
    frame.solarRadiation = pd.to_numeric(frame.solarRadiation, errors="raise").replace(
        -999, np.nan
    )
    values = frame.solarRadiation
    if (
        np.isinf(values).any()
        or (values.dropna() < 0).any()
        or not values.notna().any()
    ):
        raise ValueError(f"Invalid historical Rs for {(latitude,longitude)}")
    if source == "NASA POWER":
        tmp = path.with_suffix(".tmp")
        frame.to_parquet(tmp, index=False)
        tmp.replace(path)
    # Match the original calendar-day climatology. Leap days have their own mean.
    table = frame.groupby(frame.date.dt.strftime("%m-%d")).solarRadiation.agg(
        ["mean", "count"]
    )
    valid = frame.loc[values.notna(), "date"]
    report = dict(
        latitude=latitude,
        longitude=longitude,
        requestedStart=start,
        requestedEnd=end,
        firstValidYear=int(valid.dt.year.min()),
        lastValidYear=int(valid.dt.year.max()),
        validDays=int(values.notna().sum()),
        expectedDays=len(pd.date_range(f"{start}-01-01", f"{end}-12-31")),
        minimumCalendarDaySupport=int(table["count"].min()),
        source=source,
    )
    return table, report


def build(points, weather, cache, cfg, online=True, legacyCache=None):
    """Return aligned unnormalized (point, DAS) arrays for the three Rs scenarios."""
    start, end = cfg["years"]
    if not 1981 <= start <= end < 2024 or cfg["grid"] <= 0:
        raise ValueError("Historical period must precede both Test seasons.")
    days = np.arange(147)
    keys = [gridKey(p, cfg["grid"]) for p in points.itertuples()]
    hist, report = {}, []
    for lat, lon in tqdm(
        sorted(set(keys)), desc="Historical solar radiation", unit="location"
    ):
        hist[(lat, lon)], row = history(
            lat, lon, (start, end), Path(cache), legacyCache, online
        )
        report.append(row)
    actual, clim, temp = [], [], []
    groups = weather.groupby("PointID")
    for p, key in zip(points.itertuples(), keys):
        r = (
            groups.get_group(p.PointID)
            .set_index("daysAfterSowing", verify_integrity=True)
            .loc[days]
        )
        dates = pd.DatetimeIndex(pd.to_datetime(r.date))
        expected = pd.date_range(p.SowingDate, periods=len(days))
        if not dates.equals(expected):
            raise ValueError(f"Weather dates mismatch for PointID {p.PointID}")
        actual.append(r.solarRadiation.to_numpy(dtype=float))
        temp.append(r.meanTemperature.to_numpy(dtype=float))
        clim.append(
            hist[key].reindex(dates.strftime("%m-%d"))["mean"].to_numpy(dtype=float)
        )
    actual, clim, temp = map(np.stack, (actual, clim, temp))
    if (
        not np.isfinite([actual, clim, temp]).all()
        or (actual < 0).any()
        or (clim < 0).any()
    ):
        raise ValueError(
            "Missing or invalid current or historical radiation/temperature."
        )
    return (
        dict(
            hybrid=np.where(days <= 62, actual, clim),
            observed=actual,
            climatological=clim,
        ),
        temp,
        pd.DataFrame(report),
    )
