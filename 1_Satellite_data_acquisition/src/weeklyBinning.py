"""Weekly aggregation of daily polygon data. 

NDVI is filtered per pixel before weekly averaging, then reconstructed with
the original retrospective interpolation. The isInterpolated flag identifies
filled bins. The NDVI cache metadata records the input fingerprint and the
filtering configuration. Forecast inputs require separate, time-restricted
processing. No fitted statistics, experimental splits, or predictor selection
are used here.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import os
import json

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .parquetStorage import getParquetPath, writeParquetFile


weeklyBinDays = 7
firstDayAfterSowing = 0
lastDayAfterSowing = 150
numberOfWeeklyBins = (lastDayAfterSowing - firstDayAfterSowing) // weeklyBinDays + 1
weatherMeanColumns = [
    'meanTemperature', 'precipitation', 'solarRadiation', 'photoperiodHours',
    'growingDegreeDays', 'photothermalQuotient', 'photoperiodThermalProduct',
]
weatherLastColumns = ['cumulativeGrowingDegreeDays', 'cumulativePrecipitation']
weeklyNdviColumns = ['pixelId', 'weeklyBin', 'ndvi', 'isInterpolated']
weeklyWeatherColumns = ['weeklyBin', *weatherMeanColumns, *weatherLastColumns, 'isInterpolated']
weeklyDatasets = ('weeklyNdvi', 'weeklyWeather')


ndviCacheMetadataKey = b'weeklyNdviProcessing'
ndviProcessingVersion = 1
pixelValleyDefaults = {
    'previousDropThreshold': 0.10,
    'nextDropThreshold': 0.10,
    'meanDropThreshold': 0.10,
    'maximumNeighborGapDays': 60,
    'maximumIterations': 3,
    'enableNegativeValleyRule': True,
    'highNeighborThreshold': 0.30,
    'minimumValleyDetectionDas': 20,
}
ndviDiagnosticColumns = [
    'numberOfDailyObservations', 'numberOfRejectedObservations',
    'numberOfRejectedObservationsWithinBinningRange', 'numberOfAffectedPixels',
    'numberOfObservedBinsBeforeFiltering', 'numberOfObservedBinsAfterFiltering',
    'numberOfBinsLostToFiltering', 'numberOfModifiedObservedBins',
    'sumAbsoluteObservedBinDifference', 'numberOfInterpolatedBins',
    'numberOfOutputPixels', 'numberOfRejectedBefore20Das',
]


def resolvePixelValleyParameters(pixelValleyParameters=None):
    """Return a complete, JSON-compatible filter configuration."""
    parameters = pixelValleyDefaults.copy()
    supplied = {} if pixelValleyParameters is None else dict(pixelValleyParameters)
    unknown = set(supplied) - set(parameters)
    if unknown:
        raise ValueError(f'Unknown pixel valley parameters: {sorted(unknown)}')
    parameters.update(supplied)
    for name in parameters:
        value = parameters[name]
        if name == 'enableNegativeValleyRule':
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(f'{name} must be boolean')
            parameters[name] = bool(value)
        elif name == 'maximumIterations':
            if not isinstance(value, (int, np.integer)) or not 0 <= value <= 127:
                raise ValueError(f'{name} must be an integer from 0 to 127')
            parameters[name] = int(value)
        else:
            value = float(value)
            if not np.isfinite(value):
                raise ValueError(f'{name} must be finite')
            if name in ('previousDropThreshold', 'nextDropThreshold', 'meanDropThreshold', 'maximumNeighborGapDays') and value < 0:
                raise ValueError(f'{name} must be nonnegative')
            parameters[name] = value
    return parameters


def getDailyInputFingerprint(inputPath):
    """Cheap source identity check without rereading the entire daily file."""
    stat = Path(inputPath).stat()
    return {'name': Path(inputPath).name, 'sizeBytes': stat.st_size, 'modifiedTimeNs': stat.st_mtime_ns}


def buildNdviProvenance(inputPath, applyPixelValleyFiltering=True, pixelValleyParameters=None):
    return {
        'processingVersion': ndviProcessingVersion,
        'dailyInput': getDailyInputFingerprint(inputPath),
        'applyPixelValleyFiltering': bool(applyPixelValleyFiltering),
        'pixelValleyParameters': resolvePixelValleyParameters(pixelValleyParameters) if applyPixelValleyFiltering else {},
        'filterWindow': 'allAvailableDailyObservations' if applyPixelValleyFiltering else None,
        'weeklyBinDays': weeklyBinDays,
        'firstDayAfterSowing': firstDayAfterSowing,
        'lastDayAfterSowing': lastDayAfterSowing,
        'aggregation': 'mean',
        'interpolation': 'linearBothDirections',
    }


def readNdviCacheMetadata(parquetPath):
    """Read processing provenance and diagnostics from the Parquet footer only."""
    import pyarrow.parquet as pq
    try:
        metadata = pq.read_metadata(parquetPath).metadata or {}
        return json.loads(metadata[ndviCacheMetadataKey])
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return None


def getWeeklyBinIndex():
    return pd.Index(np.arange(numberOfWeeklyBins, dtype=np.int16), name='weeklyBin')


def prepareDailyRecords(dailyData, valueColumns, includePixelId=False):
    """Replicate legacy numeric conversion and inclusive DAS filtering."""
    requiredColumns = ['date', 'daysAfterSowing', *(['pixelId'] if includePixelId else []), *valueColumns]
    missingColumns = set(requiredColumns) - set(dailyData.columns)
    if missingColumns:
        raise ValueError(f'Missing daily columns: {sorted(missingColumns)}')
    records = dailyData[requiredColumns].copy()
    records['date'] = pd.to_datetime(records['date'], errors='coerce').dt.normalize()
    for column in requiredColumns[1:]:
        records[column] = pd.to_numeric(records[column], errors='coerce')
    keyColumns = ['date', 'daysAfterSowing'] + (['pixelId'] if includePixelId else [])
    records = records.dropna(subset=keyColumns).copy()
    records['daysAfterSowing'] = records['daysAfterSowing'].astype(int)
    if includePixelId:
        records['pixelId'] = records['pixelId'].astype(np.int32)
    records = records.loc[records['daysAfterSowing'].between(firstDayAfterSowing, lastDayAfterSowing)].copy()
    if records.empty:
        raise ValueError('No valid daily records in the configured DAS range')
    records['weeklyBin'] = ((records['daysAfterSowing'] - firstDayAfterSowing) // weeklyBinDays).astype(np.int16)
    return records


def buildWeeklyNdvi(dailyNdvi, applyPixelValleyFiltering=True, pixelValleyParameters=None,
                    returnDiagnostics=False):
    """Filter the daily trajectories BEFORE binning; retain the original weekly schema.

    The filter uses all available daily dates, including dates outside 0–150 DAS,
    as potential neighbors. Only the weekly aggregation is restricted to 0–150.
    Do not use this retrospective result directly as forecast input.
    """
    parameters = resolvePixelValleyParameters(pixelValleyParameters)
    # The original binning path is unchanged when filtering is disabled.
    records = prepareDailyRecords(dailyNdvi, ['ndvi'], includePixelId=True)
    records = records.sort_values(['pixelId', 'daysAfterSowing', 'date'])
    originalObserved = None
    if returnDiagnostics:
        originalObserved = (records.groupby(['pixelId', 'weeklyBin'], observed=True)['ndvi']
                            .mean().unstack('weeklyBin').reindex(columns=getWeeklyBinIndex()).astype(float))
    diagnostics = dict.fromkeys(ndviDiagnosticColumns, 0)
    if applyPixelValleyFiltering:
        from .temporalFiltering import filterFieldPixelNdviValleys
        fullDaily = dailyNdvi[['date', 'daysAfterSowing', 'pixelId', 'ndvi']].copy()
        fullDaily['date'] = pd.to_datetime(fullDaily['date'], errors='coerce').dt.normalize()
        for name in ('daysAfterSowing', 'pixelId', 'ndvi'):
            fullDaily[name] = pd.to_numeric(fullDaily[name], errors='coerce')
        fullDaily = fullDaily.dropna(subset=['date', 'daysAfterSowing', 'pixelId']).copy()
        fullDaily = fullDaily.loc[np.isfinite(fullDaily['daysAfterSowing']) & np.isfinite(fullDaily['pixelId'])].copy()
        fullDaily['ndvi'] = fullDaily['ndvi'].where(np.isfinite(fullDaily['ndvi']))
        filtered = filterFieldPixelNdviValleys(fullDaily, **parameters)
        if returnDiagnostics:
            rejected = filtered.loc[filtered['isPixelValley']]
            diagnostics.update({
                'numberOfDailyObservations': int(filtered['ndvi'].notna().sum()),
                'numberOfRejectedObservations': len(rejected),
                'numberOfRejectedObservationsWithinBinningRange': int(rejected['daysAfterSowing'].between(firstDayAfterSowing, lastDayAfterSowing).sum()),
                'numberOfAffectedPixels': int(rejected['pixelId'].nunique()),
                'numberOfRejectedBefore20Das': int(rejected['daysAfterSowing'].lt(20).sum()),
            })
        filtered['ndvi'] = filtered['ndviFiltered']
        records = prepareDailyRecords(filtered, ['ndvi'], includePixelId=True)
    elif returnDiagnostics:
        diagnostics['numberOfDailyObservations'] = int(pd.to_numeric(dailyNdvi['ndvi'], errors='coerce').notna().sum())
    records = records.sort_values(['pixelId', 'daysAfterSowing', 'date'])
    observed = (records.groupby(['pixelId', 'weeklyBin'], observed=True)['ndvi']
                .mean().unstack('weeklyBin').reindex(columns=getWeeklyBinIndex()).astype(float))
    if returnDiagnostics:
        before, after = originalObserved.align(observed, join='outer')
        comparable = before.notna() & after.notna()
        difference = (after - before).abs().where(comparable)
        diagnostics.update({
            'numberOfObservedBinsBeforeFiltering': int(before.notna().to_numpy().sum()),
            'numberOfObservedBinsAfterFiltering': int(after.notna().to_numpy().sum()),
            'numberOfBinsLostToFiltering': int((before.notna() & after.isna()).to_numpy().sum()),
            'numberOfModifiedObservedBins': int((difference > 1e-8).to_numpy().sum()),
            'sumAbsoluteObservedBinDifference': float(difference.sum().sum()),
        })
    observed = observed.loc[observed.notna().any(axis=1)]
    if observed.empty:
        raise ValueError('No pixel has an observed NDVI bin')
    values = observed.interpolate(method='linear', axis=1, limit_direction='both')
    flags = observed.isna() & values.notna()
    result = pd.DataFrame({
        'pixelId': np.repeat(observed.index.to_numpy(dtype=np.int32), numberOfWeeklyBins),
        'weeklyBin': np.tile(getWeeklyBinIndex().to_numpy(dtype=np.int16), len(observed)),
        'ndvi': values.to_numpy(dtype=np.float32).ravel(),
        'isInterpolated': flags.to_numpy(dtype=np.int8).ravel(),
    }, columns=weeklyNdviColumns)
    if returnDiagnostics:
        diagnostics['numberOfInterpolatedBins'] = int(flags.to_numpy().sum())
        diagnostics['numberOfOutputPixels'] = len(observed)
        return result, diagnostics
    return result


def buildWeeklyWeather(dailyWeather):
    """Mean noncumulative variables; last nonmissing value for cumulative ones."""
    records = prepareDailyRecords(dailyWeather, weatherMeanColumns + weatherLastColumns)
    records = records.sort_values(['daysAfterSowing', 'date'])
    bins = getWeeklyBinIndex()
    grouped = records.groupby('weeklyBin', observed=True)
    output = pd.DataFrame({'weeklyBin': bins.to_numpy(dtype=np.int16)})
    flags = np.zeros(len(bins), dtype=np.int8)
    for column in weatherMeanColumns + weatherLastColumns:
        series = (grouped[column].last() if column in weatherLastColumns else grouped[column].mean())
        series = series.reindex(bins).astype(float)
        if not series.notna().any():
            raise ValueError(f'No valid weekly values for {column}')
        filled = series.interpolate(method='linear', limit_direction='both')
        flags |= (series.isna() & filled.notna()).to_numpy(dtype=np.int8)
        output[column] = filled.to_numpy(dtype=np.float32)
    output['isInterpolated'] = flags
    return output[weeklyWeatherColumns]


def getWeeklyParquetPath(fieldId, outputDirectory, datasetName):
    if datasetName not in weeklyDatasets:
        raise ValueError(f'Unknown weekly dataset: {datasetName}')
    return getParquetPath(fieldId, outputDirectory, datasetName)


def validateWeeklyCache(parquetPath, datasetName):
    """Validate footer, exact names/types and compatible row count, not provenance."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    expected = weeklyWeatherColumns if datasetName == 'weeklyWeather' else weeklyNdviColumns
    try:
        parquet = pq.ParquetFile(parquetPath)
        schema = parquet.schema_arrow
        rows = parquet.metadata.num_rows
        if set(schema.names) != set(expected) or len(schema.names) != len(expected):
            return False
        types = {'pixelId': pa.int32(), 'weeklyBin': pa.int16(), 'isInterpolated': pa.int8()}
        if any(schema.field(column).type != types.get(column, pa.float32()) for column in expected):
            return False
        return rows == numberOfWeeklyBins if datasetName == 'weeklyWeather' else rows > 0 and rows % numberOfWeeklyBins == 0
    except Exception:
        return False


def buildWeeklyBinningInventory(fields, dataDirectory, datasetNames=weeklyDatasets,
                                useCache=True, validateCacheSchema=True, forceFieldIds=None,
                                checkInputModificationTime=False, applyPixelValleyFiltering=True,
                                pixelValleyParameters=None):
    """Reuse NDVI only if schema (when enabled) AND provenance match.

    Historical NDVI files without provenance are pending once. Weather retains
    the original cache policy. Daily inputs are never changed.
    """
    dataDirectory = Path(dataDirectory)
    datasetNames = tuple(datasetNames)
    if not datasetNames or len(set(datasetNames)) != len(datasetNames) or not set(datasetNames).issubset(weeklyDatasets):
        raise ValueError('Select unique supported weekly datasets')
    parameters = resolvePixelValleyParameters(pixelValleyParameters)
    ids = fields['fieldId'].astype(str)
    if ids.duplicated().any():
        raise ValueError('Duplicate field IDs would overwrite weekly files')
    forced = set(map(str, [] if forceFieldIds is None else forceFieldIds))
    unknown = forced - set(ids)
    if unknown:
        raise ValueError(f'Forced field IDs not in the selected field inventory: {sorted(unknown)}')
    rows = []
    for datasetName in datasetNames:
        dailyDataset = 'dailyWeather' if datasetName == 'weeklyWeather' else 'dailyNdvi'
        for fieldId in ids:
            inputPath = getParquetPath(fieldId, dataDirectory / dailyDataset, dailyDataset)
            outputPath = getWeeklyParquetPath(fieldId, dataDirectory / datasetName, datasetName)
            provenance = None
            cachedDiagnostics = {}
            if datasetName == 'weeklyNdvi' and inputPath.is_file():
                provenance = buildNdviProvenance(inputPath, applyPixelValleyFiltering, parameters)
            if not inputPath.is_file():
                status, reason = 'missingInput', 'missingDailyInput'
            elif fieldId in forced:
                status, reason = 'pending', 'forcedRefresh'
            elif not useCache:
                status, reason = 'pending', 'cacheDisabled'
            elif not outputPath.is_file():
                status, reason = 'pending', 'missingWeeklyOutput'
            elif validateCacheSchema and not validateWeeklyCache(outputPath, datasetName):
                status, reason = 'pending', 'invalidWeeklySchema'
            elif datasetName == 'weeklyNdvi':
                metadata = readNdviCacheMetadata(outputPath)
                if not isinstance(metadata, dict) or metadata.get('provenance') != provenance:
                    status, reason = 'pending', 'missingOrDifferentNdviProvenance'
                else:
                    status, reason = 'cached', 'matchingNdviProvenance'
                    cachedDiagnostics = metadata.get('diagnostics', {})
            elif checkInputModificationTime and inputPath.stat().st_mtime_ns > outputPath.stat().st_mtime_ns:
                status, reason = 'pending', 'dailyInputNewer'
            else:
                status, reason = 'cached', 'existingWeeklyWeather'
            rows.append({'fieldId': fieldId, 'datasetName': datasetName, 'inputPath': str(inputPath),
                         'outputPath': str(outputPath), 'status': status, 'cacheReason': reason,
                         'ndviProvenance': json.dumps(provenance, sort_keys=True) if provenance is not None else None,
                         'numberOfRows': None, 'error': None,
                         **{name: cachedDiagnostics.get(name) for name in ndviDiagnosticColumns}})
    return pd.DataFrame(rows)


def processWeeklyFile(inputPath, outputPath, datasetName, ndviProvenance=None):
    """Compute one derived file and atomically replace it after successful validation."""
    diagnostics = {}
    metadata = None
    if datasetName == 'weeklyWeather':
        columns = ['date', 'daysAfterSowing', *weatherMeanColumns, *weatherLastColumns]
        result = buildWeeklyWeather(pd.read_parquet(inputPath, columns=columns))
    elif datasetName == 'weeklyNdvi':
        provenance = (json.loads(ndviProvenance) if ndviProvenance is not None
                      else buildNdviProvenance(inputPath))
        if provenance['dailyInput'] != getDailyInputFingerprint(inputPath):
            raise RuntimeError('Daily NDVI changed after inventory; rebuild inventory before retrying')
        columns = ['date', 'daysAfterSowing', 'pixelId', 'ndvi']
        result, diagnostics = buildWeeklyNdvi(
            pd.read_parquet(inputPath, columns=columns),
            applyPixelValleyFiltering=provenance['applyPixelValleyFiltering'],
            pixelValleyParameters=provenance['pixelValleyParameters'],
            returnDiagnostics=True,
        )
        if provenance['dailyInput'] != getDailyInputFingerprint(inputPath):
            raise RuntimeError('Daily NDVI changed during processing; weekly output not replaced')
        metadata = {ndviCacheMetadataKey: json.dumps({'provenance': provenance, 'diagnostics': diagnostics},
                                                    sort_keys=True, allow_nan=False).encode('utf-8')}
    else:
        raise ValueError(f'Unknown dataset: {datasetName}')
    writeParquetFile(result, outputPath, metadata=metadata)
    return {'numberOfRows': len(result), **diagnostics}


def executeWeeklyBinning(inventory, reportDirectory, runBinning=True, maximumWorkers=4,
                         maximumFieldsToProcess=None, showProgress=True):
    """Process pending items and report every selected field/dataset pair."""
    results = inventory.copy().reset_index(drop=True)
    pending = results.loc[results['status'].eq('pending')]
    results.loc[pending.index, 'status'] = 'deferred'
    if maximumFieldsToProcess is not None and maximumFieldsToProcess < 0:
        raise ValueError('maximumFieldsToProcess must be nonnegative or None')
    if maximumWorkers in (None, -1):
        maximumWorkers = os.cpu_count() or 1
    if maximumWorkers < 1:
        raise ValueError('maximumWorkers must be positive, None or -1')
    if pending.empty:
        print('No pending weekly files.')
    elif not runBinning:
        print('Weekly binning disabled; pending files remain deferred.')
    if runBinning and not pending.empty:
        selectedIds = pending['fieldId'].drop_duplicates().iloc[:maximumFieldsToProcess]
        selected = pending.loc[pending['fieldId'].isin(selectedIds)]
        print(f'Processing {len(selected):,} files across {len(selectedIds):,} fields.')
        if not selected.empty:
            with ProcessPoolExecutor(max_workers=min(maximumWorkers, len(selected))) as executor:
                futures = {executor.submit(processWeeklyFile, row.inputPath, row.outputPath, row.datasetName, row.ndviProvenance): index
                           for index, row in selected.iterrows()}
                for future in tqdm(as_completed(futures), total=len(futures), desc='Weekly binning', unit='file', disable=not showProgress):
                    index = futures[future]
                    try:
                        for name, value in future.result().items():
                            results.at[index, name] = value
                        results.at[index, 'status'] = 'processed'
                    except Exception as error:
                        results.at[index, 'status'] = 'failed'
                        results.at[index, 'error'] = repr(error)
    reportDirectory = Path(reportDirectory)
    reportDirectory.mkdir(parents=True, exist_ok=True)
    results.to_csv(reportDirectory / 'weeklyBinningResults.csv', index=False)
    results.loc[results['status'].isin(['failed', 'missingInput'])].to_csv(reportDirectory / 'weeklyBinningErrors.csv', index=False)
    return results


def summarizeWeeklyBinning(results):
    return (results.groupby(['datasetName', 'status']).size().unstack(fill_value=0)
            .reindex(columns=['cached', 'processed', 'missingInput', 'pending', 'deferred', 'failed'], fill_value=0))
