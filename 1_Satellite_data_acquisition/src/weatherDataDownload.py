"""NASA POWER daily weather acquisition with local Parquet reuse."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time
import math
import pandas as pd
import requests
import shutil
from tqdm.auto import tqdm
from datetime import datetime, timezone
from .agroclimaticVariables import calculateAgroclimaticVariables
from .fieldGeometries import parseGeoJson, validateFieldGeometry
from .parquetStorage import getParquetPath, validateParquetSchema, writeParquetFile

weatherParameters = {'T2M': 'meanTemperature', 'PRECTOTCORR': 'precipitation', 'ALLSKY_SFC_SW_DWN': 'solarRadiation'}
dailyWeatherColumns = ('date', 'meanTemperature', 'precipitation', 'solarRadiation', 'fieldId', 'daysAfterSowing', 'dayOfYear', 'photoperiodHours', 'growingDegreeDays', 'cumulativeGrowingDegreeDays', 'cumulativePrecipitation', 'photothermalQuotient', 'photoperiodThermalProduct')


def getDailyWeatherPolygonParquetPath(fieldId, outputDirectory):
    return getParquetPath(fieldId, outputDirectory, 'dailyWeather')


def calculateWeatherCoordinates(polygonGeoJson, coordinateMethod='legacyVertexMean'):
    """Return (latitude, longitude). Legacy mode includes the closing vertex."""
    geoJson = parseGeoJson(polygonGeoJson)
    geometry = validateFieldGeometry(geoJson)
    if coordinateMethod == 'legacyVertexMean':
        ring = geoJson['coordinates'][0] if geoJson['type'] == 'Polygon' else geoJson['coordinates'][0][0]
        return sum(point[1] for point in ring) / len(ring), sum(point[0] for point in ring) / len(ring)
    if coordinateMethod == 'geometricCentroid':
        centroid = geometry.centroid
        return centroid.y, centroid.x
    raise ValueError(f'Unknown coordinate method: {coordinateMethod}')


def calculateWeatherDateRange(sowingDate, startDaysAfterSowing=-10, endDaysAfterSowing=160):
    """Return inclusive NASA POWER date bounds."""
    sowingDate = pd.Timestamp(sowingDate).normalize()
    if pd.isna(sowingDate) or startDaysAfterSowing > endDaysAfterSowing:
        raise ValueError('Invalid acquisition dates.')
    return (sowingDate + pd.Timedelta(days=startDaysAfterSowing), sowingDate + pd.Timedelta(days=endDaysAfterSowing))


def requestPowerJson(url, requestParameters, maximumAttempts=3, retryDelaySeconds=2.0, timeoutSeconds=60):
    """Retrieve JSON with bounded retries; retry transient failures only."""
    if maximumAttempts < 1 or retryDelaySeconds < 0 or timeoutSeconds <= 0:
        raise ValueError('Invalid request settings.')
    for attempt in range(maximumAttempts):
        try:
            response = requests.get(url, params=requestParameters, timeout=timeoutSeconds, headers={'User-Agent': 'barley-weather-research/python-requests'})
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as error:
            status = getattr(getattr(error, 'response', None), 'status_code', None)
            if attempt == maximumAttempts - 1 or (status is not None and 400 <= status < 500 and status not in (408, 429)):
                raise RuntimeError(f'NASA POWER request failed: {error}') from error
            time.sleep(retryDelaySeconds * 2 ** attempt)


def parsePowerDailyWeather(payload, startDate, endDate):
    """Parse the response and reject missing dates or NASA fill values."""
    parameterData = payload['properties']['parameter']
    expectedDates = pd.date_range(startDate, endDate, freq='D')
    dateKeys = expectedDates.strftime('%Y%m%d')
    fillValue = payload.get('header', {}).get('fill_value', -999)
    result = pd.DataFrame({'date': expectedDates})
    for parameter, column in weatherParameters.items():
        series = parameterData[parameter]
        result[column] = pd.to_numeric(pd.Series([series.get(key) for key in dateKeys]), errors='coerce').astype('float64')
        if result[column].isna().any() or (result[column] == float(fillValue)).any() or (result[column] == -999).any() or not result[column].map(math.isfinite).all():
            raise ValueError(f'Incomplete NASA POWER daily data: {parameter}.')
    if (result[['precipitation', 'solarRadiation']] < 0).any().any():
        raise ValueError('Negative precipitation or radiation in NASA POWER response.')
    return result


def downloadDailyWeather(latitude, longitude, startDate, endDate, maximumAttempts=3, retryDelaySeconds=2.0, timeoutSeconds=60):
    """Download T2M, PRECTOTCORR and ALLSKY_SFC_SW_DWN (AG community)."""
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError('Invalid geographic coordinates.')
    startDate, endDate = pd.Timestamp(startDate).normalize(), pd.Timestamp(endDate).normalize()
    if pd.isna(startDate) or pd.isna(endDate) or startDate > endDate:
        raise ValueError('Invalid request date range.')
    requestParameters = {'parameters': ','.join(weatherParameters), 'community': 'AG', 'latitude': float(latitude), 'longitude': float(longitude), 'start': startDate.strftime('%Y%m%d'), 'end': endDate.strftime('%Y%m%d'), 'format': 'JSON'}
    payload = requestPowerJson('https://power.larc.nasa.gov/api/temporal/daily/point', requestParameters, maximumAttempts, retryDelaySeconds, timeoutSeconds)
    return parsePowerDailyWeather(payload, startDate, endDate)


def isDailyWeatherCacheValid(fieldId, outputDirectory, validateSchema=True):
    """Check existence and optionally footer/columns; not acquisition provenance."""
    path = getDailyWeatherPolygonParquetPath(fieldId, outputDirectory)
    return path.is_file() and (not validateSchema or validateParquetSchema(path, dailyWeatherColumns))


def buildDailyWeatherInventory(fields, outputDirectory, useCache=True, validateSchema=True, forceFieldIds=()):
    """Inventory only daily weather. No network requests or file writes."""
    forceFieldIds = {str(fieldId) for fieldId in forceFieldIds}
    inventory = pd.DataFrame(fields[['fieldId', 'sowingDate']]).copy()
    inventory['fieldId'] = inventory['fieldId'].astype(str)
    if inventory['fieldId'].duplicated().any():
        raise ValueError('Field IDs must be unique.')
    unknown = forceFieldIds - set(inventory['fieldId'])
    if unknown:
        raise ValueError(f'Unknown refresh field IDs: {sorted(unknown)}')
    inventory['growingSeason'] = pd.to_datetime(inventory['sowingDate']).dt.year
    def getStatus(fieldId):
        if not getDailyWeatherPolygonParquetPath(fieldId, outputDirectory).is_file():
            return 'missing'
        if not useCache or fieldId in forceFieldIds:
            return 'forcedRefresh'
        return 'cached' if isDailyWeatherCacheValid(fieldId, outputDirectory, validateSchema) else 'invalidCache'
    inventory['status'] = inventory['fieldId'].map(getStatus)
    return inventory


def downloadDailyWeatherPolygon(fieldId, sowingDate, polygonGeoJson, outputDirectory, useCache=True, validateSchema=True, startDaysAfterSowing=-10, endDaysAfterSowing=160, coordinateMethod='legacyVertexMean', baseTemperature=0.0, epsilon=1e-6, maximumAttempts=3, retryDelaySeconds=2.0, timeoutSeconds=60):
    """Reuse or create one daily weather Parquet using atomic storage."""
    path = getDailyWeatherPolygonParquetPath(fieldId, outputDirectory)
    if useCache and isDailyWeatherCacheValid(fieldId, outputDirectory, validateSchema):
        return path
    latitude, longitude = calculateWeatherCoordinates(polygonGeoJson, coordinateMethod)
    startDate, endDate = calculateWeatherDateRange(sowingDate, startDaysAfterSowing, endDaysAfterSowing)
    weather = downloadDailyWeather(latitude, longitude, startDate, endDate, maximumAttempts, retryDelaySeconds, timeoutSeconds)
    weather['fieldId'] = str(fieldId)
    weather['daysAfterSowing'] = (weather['date'] - pd.Timestamp(sowingDate).normalize()).dt.days.astype('int64')
    weather = calculateAgroclimaticVariables(weather, latitude, baseTemperature, epsilon)
    return writeParquetFile(weather[list(dailyWeatherColumns)], path)


def downloadAllDailyWeatherPolygons(fields, outputDirectory, useCache=True, validateSchema=True, forceFieldIds=(), maximumWorkers=5, maximumFieldsToDownload=None, **weatherParameters):
    """Download pending fields only. Return one status record per selected field."""
    if maximumWorkers < 1 or (maximumFieldsToDownload is not None and maximumFieldsToDownload < 1):
        raise ValueError('Invalid execution limits.')
    inventory = buildDailyWeatherInventory(fields, outputDirectory, useCache, validateSchema, forceFieldIds)
    records = inventory.to_dict('records')
    pending = [record for record in records if record['status'] != 'cached']
    selected = pending[:maximumFieldsToDownload]
    selectedIds = {record['fieldId'] for record in selected}
    fieldById = {str(row.fieldId): row for row in fields.itertuples(index=False)}
    for record in records:
        record['initialStatus'] = record['status']
        record['error'] = None
        if record['status'] != 'cached' and record['fieldId'] not in selectedIds:
            record['status'] = 'deferred'
    if selected:
        with ThreadPoolExecutor(max_workers=maximumWorkers) as executor:
            futures = {}
            for record in selected:
                field = fieldById[record['fieldId']]
                future = executor.submit(downloadDailyWeatherPolygon, fieldId=field.fieldId, sowingDate=field.sowingDate, polygonGeoJson=field.polygonGeoJson, outputDirectory=outputDirectory, useCache=False, validateSchema=validateSchema, **weatherParameters)
                futures[future] = record
            for future in tqdm(as_completed(futures), total=len(futures), desc='Downloading daily weather', unit='field'):
                record = futures[future]
                try:
                    future.result()
                    record['status'] = 'downloaded'
                except Exception as error:
                    record['status'] = 'failed'
                    record['error'] = repr(error)
    return pd.DataFrame(records, columns=['fieldId', 'sowingDate', 'growingSeason', 'status', 'initialStatus', 'error'])

def executeDailyWeatherAcquisition(
    fields,
    outputDirectory,
    reportDirectory,
    useCache=True,
    validateCacheSchema=True,
    forceFieldIds=None,
    runDownloads=True,
    maximumFieldsToDownload=None,
    maximumWorkers=5,
    **acquisitionParameters,
):
    """
    Execute the complete daily weather acquisition workflow.

    Existing valid Parquet files are reused when caching is enabled.
    Missing, invalid, or explicitly selected files are downloaded
    from NASA POWER.

    Existing files selected for replacement are backed up before
    downloading. No external requests are made when all required
    files are available or downloads are disabled.

    Parameters
    ----------
    fields : pandas.DataFrame or geopandas.GeoDataFrame
        Field metadata and polygon geometries.

    outputDirectory : str or pathlib.Path
        Directory containing daily weather Parquet files.

    reportDirectory : str or pathlib.Path
        Parent directory for acquisition reports and backups.

    useCache : bool, default=True
        Reuse existing valid Parquet files.

    validateCacheSchema : bool, default=True
        Validate the schema of existing Parquet files.

    forceFieldIds : iterable or None, default=None
        Field identifiers explicitly selected for reacquisition.

    runDownloads : bool, default=True
        Enable external requests to NASA POWER.

    maximumFieldsToDownload : int or None, default=None
        Maximum number of pending fields to download.
        None processes all pending fields.

    maximumWorkers : int, default=5
        Maximum number of concurrent download workers.

    **acquisitionParameters
        Parameters forwarded to the daily weather downloader.

    Returns
    -------
    acquisitionResults : pandas.DataFrame
        Initial and final acquisition status for each field.

    runDirectory : pathlib.Path
        Directory created for the current acquisition run.
    """

    # Validate execution parameters.
    if maximumWorkers < 1:
        raise ValueError("maximumWorkers must be at least 1.")

    if (
        maximumFieldsToDownload is not None
        and maximumFieldsToDownload < 1
    ):
        raise ValueError("maximumFieldsToDownload must be positive or None.")

    if forceFieldIds is None:
        forceFieldIds = []

    outputDirectory = Path(outputDirectory)
    reportDirectory = Path(reportDirectory)

    # Create the acquisition run directory.
    runId = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")

    runDirectory = reportDirectory / runId

    runDirectory.mkdir(parents=True,exist_ok=False)

    # Inspect existing daily weather files.
    dailyWeatherInventory = buildDailyWeatherInventory(
        fields=fields,
        outputDirectory=outputDirectory,
        useCache=useCache,
        validateSchema=validateCacheSchema,
        forceFieldIds=forceFieldIds,
    )

    cachedFields = dailyWeatherInventory.loc[
        dailyWeatherInventory["status"].eq("cached")
    ]

    pendingFields = dailyWeatherInventory.loc[
        dailyWeatherInventory["status"].ne("cached")
    ].copy()

    selectedPendingFields = pendingFields.iloc[
        :maximumFieldsToDownload
    ].copy()

    # Initialize acquisition results.
    acquisitionResults = dailyWeatherInventory.rename(
        columns={"status": "initialStatus"}
    ).copy()

    acquisitionResults["status"] = (
        acquisitionResults["initialStatus"].where(
            acquisitionResults["initialStatus"].eq("cached"),
            "deferred"
        )
    )

    acquisitionResults["error"] = None

    numberOfFields = len(dailyWeatherInventory)
    numberOfCachedFields = len(cachedFields)
    numberOfPendingFields = len(pendingFields)

    # Handle runs without selected fields.
    if dailyWeatherInventory.empty:

        print("No fields were selected for weather acquisition.")
        print("No NASA POWER requests were made.")

        return acquisitionResults, runDirectory

    # Reuse existing data when no downloads are required.
    if pendingFields.empty:

        print(
            f"All {numberOfFields:,} daily weather files "
            "are already available locally."
        )

        print("No new downloads were required.")
        print("Existing Parquet files were reused.")
        print("No NASA POWER requests were made.")

        return acquisitionResults, runDirectory

    # Return the inventory when downloads are disabled.
    if not runDownloads:

        print("Daily weather downloads are disabled.")

        print(
            f"Existing cached fields: "
            f"{numberOfCachedFields:,}."
        )

        print(
            f"Pending fields: "
            f"{numberOfPendingFields:,}."
        )

        print("No NASA POWER requests were made.")

        return acquisitionResults, runDirectory

    # Select fields scheduled for downloading.
    selectedFieldIds = set(
        selectedPendingFields["fieldId"].astype(str)
    )

    fieldsToDownload = fields.loc[
        fields["fieldId"].astype(str).isin(selectedFieldIds)
    ].copy()

    # Back up existing files before replacement.
    backupDirectory = runDirectory / "backup"
    numberOfBackups = 0
    for fieldId in selectedFieldIds:
        parquetPath = getDailyWeatherPolygonParquetPath(
            fieldId,
            outputDirectory
        )
        if parquetPath.is_file():
            backupDirectory.mkdir(
                parents=True,
                exist_ok=True
            )
            shutil.copy2(
                parquetPath,
                backupDirectory / parquetPath.name
            )
            numberOfBackups += 1

    # Report acquisition progress.
    print(
        f"Reusing {numberOfCachedFields:,} "
        "cached daily weather files."
    )
    print(
        f"Downloading {len(fieldsToDownload):,} "
        "pending fields from NASA POWER."
    )
    if numberOfBackups > 0:

        print(
            f"Existing files backed up: "
            f"{numberOfBackups:,}."
        )

    # Download only fields selected by the cache audit.
    downloadResults = downloadAllDailyWeatherPolygons(
        fields=fieldsToDownload,
        outputDirectory=outputDirectory,
        useCache=False,
        validateSchema=validateCacheSchema,
        maximumWorkers=maximumWorkers,
        maximumFieldsToDownload=None,
        **acquisitionParameters,
    )

    # Update acquisition results.
    resultByField = downloadResults.set_index("fieldId")
    selectedMask = acquisitionResults["fieldId"].isin(
        selectedFieldIds
    )
    for column in ["status", "error"]:
        acquisitionResults.loc[selectedMask, column] = (
            acquisitionResults.loc[selectedMask, "fieldId"]
            .map(resultByField[column])
        )

    # Identify selected fields without a reported result.
    missingResultMask = (
        selectedMask
        & acquisitionResults["status"].isna()
    )

    acquisitionResults.loc[
        missingResultMask, "status"
    ] = "failed"

    acquisitionResults.loc[
        missingResultMask, "error"
    ] = "No acquisition result was returned for this field."

    return acquisitionResults, runDirectory
