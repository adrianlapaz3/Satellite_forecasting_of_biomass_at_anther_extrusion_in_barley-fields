"""Optional field- and pixel-level diagnostics of the retrospective NDVI filter."""
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from .ndviDataDownload import getFieldNdviCollection
from .parquetStorage import getDailyNdviPolygonParquetPath


def buildTemporalDiagnosticTable(features, retainedTimestamps, minimumValidPixelFraction):
    """Classify the actual filter output; no independent valley detector is used."""
    columns = ['system:time_start', 'daysAfterSowing', 'originalValue',
               'fieldNdviStatistic', 'fieldNdviStatisticFiltered', 'isCloud',
               'validPixelFraction', 'dropFromPrevious', 'dropFromNext',
               'dropFromNeighborMean', 'daysFromPrevious', 'daysToNext']
    table = pd.DataFrame([feature['properties'] for feature in features]).reindex(columns=columns)
    for column in columns:
        table[column] = pd.to_numeric(table[column], errors='coerce')
    table['date'] = pd.to_datetime(table['system:time_start'], unit='ms', utc=True)
    table['ndvi'] = table['originalValue'].fillna(table['fieldNdviStatistic'])
    table['isRetained'] = table['system:time_start'].isin(retainedTimestamps)
    table['isValley'] = table['isCloud'].eq(1)
    table['hasLowValidPixelFraction'] = table['validPixelFraction'].lt(minimumValidPixelFraction)
    table['status'] = 'Other rejection'
    table.loc[table['hasLowValidPixelFraction'], 'status'] = 'Low valid pixel fraction'
    table.loc[table['isValley'], 'status'] = 'Valley flagged'
    table.loc[table['isValley'] & table['hasLowValidPixelFraction'], 'status'] = 'Valley and low valid pixel fraction'
    table.loc[table['isRetained'], 'status'] = 'Retained'
    return table.sort_values('system:time_start').reset_index(drop=True)


def inspectFieldTemporalFiltering(fields, fieldId, earthEngineProject, acquisitionParameters):
    """Request only field-level statistics from EE, without writing pixel Parquet files."""
    import ee
    selected = fields.loc[fields['fieldId'].astype(str).eq(str(fieldId))]
    if len(selected) != 1:
        raise ValueError(f'Expected exactly one selected field with ID {fieldId}; found {len(selected)}.')
    field = selected.iloc[0]
    ee.Initialize(project=earthEngineProject)
    parameters = prepareDiagnosticAcquisitionParameters(acquisitionParameters)
    filteredCollection, candidateCollection, _, filteredSeries, _, _ = getFieldNdviCollection(
        fieldGeometry=field['polygonGeoJson'], sowingDate=field['sowingDate'], **parameters)
    retainedTimestamps = filteredCollection.aggregate_array('system:time_start').getInfo()
    features = filteredSeries.getInfo()['features']
    table = buildTemporalDiagnosticTable(features, retainedTimestamps,
                parameters.get('minimumValidPixelFraction', 0.60))
    counts = {'candidateAcquisitions': candidateCollection.size().getInfo(),
              'diagnosticRecords': len(table),
              'retainedAcquisitions': len(retainedTimestamps),
              'flaggedValleys': int(table['isValley'].sum()),
              'lowValidPixelFraction': int(table['hasLowValidPixelFraction'].sum()),
              'rejectedDiagnosticRecords': int((~table['isRetained']).sum())}
    return table, pd.Series(counts, name='numberOfAcquisitions')


def plotFieldTemporalFiltering(table, fieldId, statisticLabel='Spatial median', outputPath=None):
    """Compare candidate statistics with retained observations and rejection flags."""
    figure, axis = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
    candidates = table.dropna(subset=['daysAfterSowing', 'ndvi'])
    retained = candidates.loc[candidates['isRetained']]
    axis.plot(candidates['daysAfterSowing'], candidates['ndvi'], color='0.65',
              linestyle='--', marker='.', linewidth=1, label='Candidate NDVI (after daily selection)')
    axis.plot(retained['daysAfterSowing'], retained['ndvi'], color='#2166ac',
              marker='o', markersize=4, linewidth=1.6, label='Retained acquisitions')
    for status, color, marker in [('Valley flagged', '#d73027', 'x'),
                                  ('Low valid pixel fraction', '#e08214', 's'),
                                  ('Valley and low valid pixel fraction', '#762a83', 'X'),
                                  ('Other rejection', '0.3', '+')]:
        rejected = candidates.loc[candidates['status'].eq(status)]
        if not rejected.empty:
            axis.scatter(rejected['daysAfterSowing'], rejected['ndvi'], color=color,
                         marker=marker, s=50, zorder=5, label=status)
    axis.set(xlabel='Days after sowing', ylabel=f'{statisticLabel} NDVI',
             title=f'Field {fieldId} — retrospective NDVI quality control', ylim=(-1, 1.02))
    axis.axvline(0, color='0.5', linestyle=':', linewidth=1, label='Sowing')
    axis.grid(alpha=0.2)
    axis.legend(loc='best', fontsize=8)
    if outputPath is not None:
        outputPath = Path(outputPath)
        outputPath.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(outputPath, dpi=300, bbox_inches='tight')
    return figure, axis



def prepareDiagnosticAcquisitionParameters(acquisitionParameters):
    """Translate the older notebook configuration to the existing acquisition API.

    Fixed filter parameters must match the actual implementation; reject changes
    rather than silently ignoring them. This does not change the filter.
    """
    parameters = dict(acquisitionParameters)
    fixedParameters = {
        'useMedian': True,
        'maximumIterations': 3,
        'meanDropThreshold': 0.10,
        'enableNegativeValleyRule': True,
        'highNeighborThreshold': 0.30,
        'deduplicateSameDay': True,
    }
    for name, expected in fixedParameters.items():
        if parameters.pop(name, expected) != expected:
            raise ValueError(f'{name} is fixed at {expected} in the current acquisition implementation.')
    threshold = parameters.get('cloudDropThreshold', 0.10)
    previousThreshold = parameters.pop('previousDropThreshold', threshold)
    nextThreshold = parameters.pop('nextDropThreshold', threshold)
    if previousThreshold != nextThreshold or (
        'cloudDropThreshold' in parameters and previousThreshold != threshold
    ):
        raise ValueError('The current acquisition API uses one common cloudDropThreshold.')
    parameters['cloudDropThreshold'] = previousThreshold
    return parameters


def inspectPixelTemporalFiltering(fields, fieldId, pixelId, dailyNdviDirectory,
                                  earthEngineProject, acquisitionParameters):
    """Sample the same cached pixel coordinate before and after field-level QC.

    Candidate acquisitions follow the existing filter's same-day selection and
    null-statistic removal. Values masked at the selected point remain missing.
    Rejection labels come from the field-level algorithm, not a new pixel filter.
    No pixel Parquet is written or changed.
    """
    import ee
    selected = fields.loc[fields['fieldId'].astype(str).eq(str(fieldId))]
    if len(selected) != 1:
        raise ValueError(f'Expected exactly one field with ID {fieldId}; found {len(selected)}.')
    field = selected.iloc[0]
    pixelId = int(pixelId)
    pixelPath = getDailyNdviPolygonParquetPath(fieldId, dailyNdviDirectory)
    coordinates = pd.read_parquet(
        pixelPath, columns=['pixelId', 'longitude', 'latitude'],
        filters=[('pixelId', '==', pixelId)],
    )[['longitude', 'latitude']].dropna().drop_duplicates()
    if len(coordinates) != 1:
        raise ValueError(f'Pixel {pixelId} must have exactly one valid coordinate pair; found {len(coordinates)}.')
    longitude, latitude = map(float, coordinates.iloc[0])
    parameters = prepareDiagnosticAcquisitionParameters(acquisitionParameters)
    spatialResolution = parameters.get('spatialResolution', 20)
    minimumValidPixelFraction = parameters.get('minimumValidPixelFraction', 0.60)

    ee.Initialize(project=earthEngineProject)
    filteredCollection, candidateCollection, _, filteredSeries, _, _ = getFieldNdviCollection(
        fieldGeometry=field['polygonGeoJson'], sowingDate=field['sowingDate'], **parameters)
    retainedTimestamps = filteredCollection.aggregate_array('system:time_start').getInfo()
    features = filteredSeries.getInfo()['features']
    table = buildTemporalDiagnosticTable(features, retainedTimestamps, minimumValidPixelFraction)
    if table.empty:
        raise ValueError('No acquisitions with valid field statistics for the current settings.')
    table = table.rename(columns={'ndvi': 'fieldMedianNdvi'})
    # Match the timestamps that actually reached the temporal filter, after deduplication.
    timestamps = table['system:time_start'].dropna().astype('int64').tolist()
    candidates = candidateCollection.filter(ee.Filter.inList('system:time_start', timestamps)).sort('system:time_start')
    candidateCount = candidates.size().getInfo()
    if not candidateCount:
        raise ValueError('No matching candidate acquisitions.')
    # Use the first retained image projection, as in the original stack sampling.
    referenceCollection = filteredCollection if retainedTimestamps else candidates
    referenceProjection = ee.Image(referenceCollection.first()).select([0]).projection()
    pixelPoint = ee.Geometry.Point([longitude, latitude])

    def samplePixel(image):
        image = ee.Image(image)
        value = image.select([0], ['pixelNdvi']).reduceRegion(
            reducer=ee.Reducer.first(), geometry=pixelPoint,
            crs=referenceProjection, scale=spatialResolution, maxPixels=1000,
        ).get('pixelNdvi')
        return ee.Feature(None, {'system:time_start': image.get('system:time_start'),
                                 'pixelNdvi': value})

    pixelFeatures = ee.FeatureCollection(candidates.toList(candidateCount).map(samplePixel)).getInfo()['features']
    pixelTable = pd.DataFrame([feature['properties'] for feature in pixelFeatures]).reindex(
        columns=['system:time_start', 'pixelNdvi'])
    pixelTable['pixelNdvi'] = pd.to_numeric(pixelTable['pixelNdvi'], errors='coerce')
    if pixelTable['system:time_start'].duplicated().any() or table['system:time_start'].duplicated().any():
        raise ValueError('Multiple images share a timestamp; inspect image identifiers before matching individual acquisitions.')
    table = table.merge(pixelTable, on='system:time_start', how='left', validate='one_to_one')
    table['fieldId'] = str(fieldId)
    table['pixelId'] = pixelId
    table['longitude'] = longitude
    table['latitude'] = latitude
    table['ndvi'] = table['pixelNdvi']
    table['hasPixelObservation'] = table['pixelNdvi'].notna()
    table['isRetainedPixelObservation'] = table['isRetained'] & table['hasPixelObservation']
    summary = pd.Series({
        'candidateAcquisitionsAfterDailySelection': len(table),
        'candidatePixelObservations': int(table['hasPixelObservation'].sum()),
        'retainedAcquisitions': int(table['isRetained'].sum()),
        'retainedPixelObservations': int(table['isRetainedPixelObservation'].sum()),
        'rejectedPixelObservations': int((~table['isRetained'] & table['hasPixelObservation']).sum()),
        'pixelObservationsFlaggedAsFieldValleys': int((~table['isRetained'] & table['isValley'] & table['hasPixelObservation']).sum()),
        'maskedPixelObservations': int((~table['hasPixelObservation']).sum()),
    }, name='numberOfAcquisitions')
    return table.sort_values('system:time_start').reset_index(drop=True), summary


def plotPixelTemporalFiltering(table, fieldId, pixelId, outputPath=None):
    """Plot the selected pixel, with rejection reasons inherited from field QC."""
    if not table['pixelNdvi'].notna().any():
        raise ValueError('No unmasked observations at this pixel with the current acquisition settings.')
    figure, axis = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
    candidates = table.sort_values('system:time_start')
    retained = candidates.loc[candidates['isRetained']]
    axis.plot(candidates['daysAfterSowing'], candidates['pixelNdvi'], color='0.6',
              linestyle='--', marker='.', linewidth=1.2, label='Pixel NDVI before temporal QC')
    axis.plot(retained['daysAfterSowing'], retained['pixelNdvi'], color='#2166ac',
              marker='o', markersize=4, linewidth=1.6, label='Retained pixel NDVI')
    for status, color, marker in [('Valley flagged', '#d73027', 'x'),
                                  ('Low valid pixel fraction', '#e08214', 's'),
                                  ('Valley and low valid pixel fraction', '#762a83', 'X'),
                                  ('Other rejection', '0.3', '+')]:
        rejected = candidates.loc[candidates['status'].eq(status) & candidates['pixelNdvi'].notna()]
        if not rejected.empty:
            axis.scatter(rejected['daysAfterSowing'], rejected['pixelNdvi'], color=color,
                         marker=marker, s=55, zorder=5, label=f'{status} (field QC)')
    axis.axvline(0, color='0.5', linestyle=':', linewidth=1, label='Sowing')
    axis.set(xlabel='Days after sowing', ylabel='Pixel NDVI',
             title=f'Field {fieldId} | Pixel {pixelId} — temporal quality control', ylim=(-1, 1.02))
    axis.grid(alpha=0.2)
    axis.legend(loc='best', fontsize=8)
    if outputPath is not None:
        outputPath = Path(outputPath)
        outputPath.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(outputPath, dpi=300, bbox_inches='tight')
    return figure, axis

def cloudScoreContaminationTable(fields, dailyNdviDirectory, earthEngineProject,
                                 fieldsPerSeason=None, randomSeed=42, clearThreshold=0.60,
                                 workers=8, qa60MaskedSeasons=(2022, 2023)):
    """Fraction of cloudy field pixels by Cloud Score+ (cs_cdf < clearThreshold) in the
    daily NDVI acquisitions already retained by the pipeline. Returns (detail, summary).

    Field geometries follow the acquisition path (parseGeoJson + ee.Geometry) and the
    same-day selection keeps the clearest tile, as the retrospective filter does.
    No Parquet file is written or changed.
    """
    import sys
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import ee
    from .fieldGeometries import parseGeoJson

    ee.Initialize(project=earthEngineProject)
    cloudScore = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED').select('cs_cdf')

    inventory = fields[['fieldId', 'sowingDate', 'polygonGeoJson']].copy()
    inventory['fieldId'] = inventory['fieldId'].astype(str)
    inventory['season'] = pd.to_datetime(inventory['sowingDate']).dt.year
    inventory = inventory[[getDailyNdviPolygonParquetPath(f, dailyNdviDirectory).is_file()
                           for f in inventory['fieldId']]]
    if fieldsPerSeason is not None:
        inventory = inventory.groupby('season', group_keys=False).apply(
            lambda g: g.sample(min(fieldsPerSeason, len(g)), random_state=randomSeed))
    print(f'{len(inventory)} field-seasons evaluated', file=sys.stderr)

    def contaminationOfField(row):
        base = {'fieldId': row.fieldId, 'season': row.season}
        try:
            daily = pd.read_parquet(getDailyNdviPolygonParquetPath(row.fieldId, dailyNdviDirectory),
                                    columns=['date'])
            dates = sorted(pd.to_datetime(daily['date']).dt.strftime('%Y-%m-%d').unique())
            geometry = ee.Geometry(parseGeoJson(row.polygonGeoJson))

            def perDate(d):
                d = ee.String(d)
                images = cloudScore.filterBounds(geometry).filterDate(ee.Date(d), ee.Date(d).advance(1, 'day'))
                image = images.max()
                stats = (image.lt(clearThreshold).rename('cloudy')
                         .addBands(image.mask().rename('valid'))
                         .reduceRegion(ee.Reducer.mean(), geometry, 20, maxPixels=1e8))
                empty = ee.Dictionary({'cloudy': None, 'valid': None, 'noCloudScore': 1})
                return ee.Feature(None, ee.Dictionary(
                    ee.Algorithms.If(images.size().gt(0), stats, empty))).set('date', d)

            for attempt in range(4):
                try:
                    result = ee.FeatureCollection(ee.List(dates).map(perDate)).getInfo()
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(5 * (attempt + 1))
            return [dict(base, date=f['properties'].get('date'),
                         cloudyFraction=f['properties'].get('cloudy'),
                         validFraction=f['properties'].get('valid'),
                         noCloudScore=f['properties'].get('noCloudScore'), error=None)
                    for f in result['features']]
        except Exception as exc:
            return [dict(base, date=None, cloudyFraction=None, validFraction=None,
                         noCloudScore=None, error=str(exc)[:120])]

    rows, done = [], 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(contaminationOfField, row) for row in inventory.itertuples()]
        for future in as_completed(futures):
            rows.extend(future.result())
            done += 1
            if done % 50 == 0 or done == len(futures):
                print(f'{done}/{len(futures)} fields', file=sys.stderr)

    detail = pd.DataFrame(rows)
    valid = detail.dropna(subset=['cloudyFraction']).copy()
    valid['qa60'] = valid['season'].map(lambda s: 'absent' if s in qa60MaskedSeasons else 'present')

    def summarize(group):
        return pd.Series({
            'fields': group['fieldId'].nunique(),
            'acquisitions': len(group),
            'meanCloudyFraction': round(group['cloudyFraction'].mean(), 4),
            'medianCloudyFraction': round(group['cloudyFraction'].median(), 4),
            'shareAcquisitionsCloudyAbove10pct': round((group['cloudyFraction'] > 0.10).mean(), 4),
            'shareAcquisitionsCloudyAbove40pct': round((group['cloudyFraction'] > 0.40).mean(), 4),
        })

    bySeason = valid.groupby('season').apply(summarize)
    bySeason.insert(0, 'qa60', ['absent' if s in qa60MaskedSeasons else 'present' for s in bySeason.index])
    byGroup = valid.groupby('qa60').apply(summarize)
    byGroup.insert(0, 'qa60', byGroup.index)
    byGroup.index = [f'QA60 {k}' for k in byGroup.index]
    summary = pd.concat([bySeason, byGroup])
    summary.index.name = 'season'
    print('fields with errors:', int(detail['error'].notna().sum()),
          '| acquisitions without Cloud Score+ image:', int(detail['noCloudScore'].fillna(0).sum()),
          file=sys.stderr)
    return detail, summary
