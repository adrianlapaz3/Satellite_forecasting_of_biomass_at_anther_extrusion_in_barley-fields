"""Field-level static descriptors derived from the original daily NDVI pixels."""
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from tqdm.auto import tqdm

from .fieldGeometries import getUtmEpsg
from .parquetStorage import getDailyNdviPolygonParquetPath, readParquetFile, writeParquetFile


staticDescriptorColumns = ["utmEasting", "utmNorthing", "sowingDayOfYear"]


def calculateFieldPixelMean(dailyNdviPath):
    """Match the original mean of the first nonmissing coordinates per pixel ID.

    Coordinate means are cast to float32, as in the original metadata table.
    Each pixel contributes once, irrespective of its acquisition count.
    """
    pixels = readParquetFile(
        dailyNdviPath, columns=["pixelId", "latitude", "longitude"]
    ).dropna().drop_duplicates(subset=["pixelId"], keep="first")
    if pixels.empty:
        raise ValueError("No valid pixel coordinates were found.")
    coordinates = pixels[["latitude", "longitude"]].to_numpy(dtype=float)
    if not np.isfinite(coordinates).all():
        raise ValueError("Nonfinite pixel coordinates.")
    if not pixels["latitude"].between(-90, 90).all() or not pixels["longitude"].between(-180, 180).all():
        raise ValueError("Pixel coordinates are outside WGS84 bounds.")
    return {
        "latitude": np.float32(pixels["latitude"].mean()),
        "longitude": np.float32(pixels["longitude"].mean()),
        "numberOfPixels": len(pixels),
    }


def calculateSowingDayOfYear(sowingDate):
    """Return the Gregorian day of year, retaining leap days (1–366)."""
    date = pd.to_datetime(sowingDate, errors="coerce")
    if pd.isna(date):
        raise ValueError("Invalid sowing date.")
    return int(date.dayofyear)


def inferReferenceUtmCrs(fields):
    """Infer a common UTM CRS from mean field coordinates.

    For exact legacy experiment reproduction, pass training fields only.
    This function does not select or create experimental partitions.
    """
    if fields.empty:
        raise ValueError("No fields available to infer the reference CRS.")
    longitude = float(fields["longitude"].to_numpy(dtype=float).mean())
    latitude = float(fields["latitude"].to_numpy(dtype=float).mean())
    if not np.isfinite([longitude, latitude]).all():
        raise ValueError("Invalid reference coordinates.")
    return getUtmEpsg(longitude, latitude)


def projectStaticDescriptors(descriptors, utmCrs):
    """Project all fields to one explicitly selected UTM CRS, in meters."""
    crs = CRS.from_user_input(utmCrs)
    if not crs.is_projected or crs.utm_zone is None:
        raise ValueError("A UTM projected CRS is required.")
    result = descriptors.copy()
    transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    easting, northing = transformer.transform(
        result["longitude"].to_numpy(dtype=float),
        result["latitude"].to_numpy(dtype=float), errcheck=True,
    )
    if not np.isfinite(easting).all() or not np.isfinite(northing).all():
        raise ValueError("Nonfinite projected coordinates.")
    result["utmEasting"] = easting
    result["utmNorthing"] = northing
    result["utmCrs"] = crs.to_string()
    return result


def buildStaticDescriptors(fields, dailyNdviDirectory, utmCrs, showProgress=True):
    """Build one unstandardized record per field; report missing or invalid inputs.

    All selected fields are inspected. No weather, weekly data or external
    service is required. Missing NDVI is not replaced with a polygon centroid.
    """
    required = {"fieldId", "sowingDate"}
    if not required.issubset(fields.columns):
        raise ValueError(f"Missing field metadata: {sorted(required - set(fields.columns))}")
    fieldIds = fields["fieldId"].astype("string").str.strip()
    if fieldIds.isna().any() or fieldIds.eq("").any() or fieldIds.duplicated().any():
        raise ValueError("Field IDs must be nonempty and unique.")
    records, errors = [], []
    rows = fields[["fieldId", "sowingDate"]].itertuples(index=False)
    for field in tqdm(rows, total=len(fields), desc="Static descriptors", disable=not showProgress):
        fieldId = str(field.fieldId).strip()
        try:
            path = getDailyNdviPolygonParquetPath(fieldId, dailyNdviDirectory)
            if not path.is_file():
                errors.append({"fieldId": fieldId, "status": "missingDailyNdvi", "error": str(path)})
                continue
            coordinates = calculateFieldPixelMean(path)
            date = pd.to_datetime(field.sowingDate, errors="coerce")
            dayOfYear = calculateSowingDayOfYear(date)
            records.append({"fieldId": fieldId, "sowingDate": date.strftime("%Y-%m-%d"),
                            "growingSeason": int(date.year), **coordinates,
                            "sowingDayOfYear": dayOfYear})
        except Exception as error:
            errors.append({"fieldId": fieldId, "status": "failed", "error": str(error)})
    descriptors = pd.DataFrame(records, columns=["fieldId", "sowingDate", "growingSeason",
                        "latitude", "longitude", "numberOfPixels", "sowingDayOfYear"])
    descriptors = projectStaticDescriptors(descriptors, utmCrs)
    descriptors = descriptors[["fieldId", "sowingDate", "growingSeason", "longitude", "latitude",
                               "utmEasting", "utmNorthing", "sowingDayOfYear", "numberOfPixels", "utmCrs"]]
    return descriptors, pd.DataFrame(errors, columns=["fieldId", "status", "error"])


def executeStaticDescriptorPreparation(fields, dailyNdviDirectory, outputDirectory,
                                       utmCrs, showProgress=True):
    """Calculate and save field descriptors and report unsuccessful fields."""
    outputDirectory = Path(outputDirectory)
    outputDirectory.mkdir(parents=True, exist_ok=True)
    descriptors, errors = buildStaticDescriptors(fields, dailyNdviDirectory, utmCrs, showProgress)
    errors.to_csv(outputDirectory / "staticDescriptorErrors.csv", index=False)
    print(f"Fields selected: {len(fields):,}")
    print(f"Descriptors calculated: {len(descriptors):,}")
    print(f"Missing daily NDVI files: {errors['status'].eq('missingDailyNdvi').sum():,}")
    print(f"Other failures: {errors['status'].eq('failed').sum():,}")
    if descriptors.empty:
        raise RuntimeError("No descriptors calculated; existing descriptor Parquet was not replaced. See error report.")
    outputPath = writeParquetFile(descriptors, outputDirectory / "fieldStaticDescriptors.parquet")
    print(f"Reference CRS: {utmCrs}")
    print(f"Saved descriptors: {outputPath}")
    return descriptors, errors
