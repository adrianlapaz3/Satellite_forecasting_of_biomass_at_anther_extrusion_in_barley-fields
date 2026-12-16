"""Calculate, filter and download pixel-level NDVI over field polygons."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import re
import time
import numpy as np
import pandas as pd
from .fieldGeometries import parseGeoJson, getFieldUtmEpsg
from .parquetStorage import (getDailyNdviPolygonParquetPath, isDailyNdviCacheValid,
                             writeParquetFile, dailyNdviColumns)
from .sentinel2Processing import (calculateAcquisitionDateRange, getSentinel2Collection,
                                  getImageTemporalProperties)


def calculateNdvi(satelliteImage, decimals=4):
    """Calculate NDVI using the legacy operation and rounding."""
    import ee

    satelliteImage = ee.Image(satelliteImage)

    ndvi = satelliteImage.normalizedDifference(
        ["B8", "B4"]
    ).rename("ndvi")

    if decimals is not None:
        factor = ee.Number(10).pow(decimals)
        ndvi = ndvi.multiply(factor).round().divide(factor)

    return ee.Image(
        ndvi.copyProperties(
            satelliteImage,
            ["system:time_start"]
        )
    )

def getFieldNdviCollection(fieldGeometry, sowingDate, startDaysAfterSowing=-10,
                           endDaysAfterSowing=160, maximumCloudCoverage=40,
                           spatialResolution=20, qa60Policy='legacy', includeFinalDay=False,
                           collectionId='COPERNICUS/S2_SR_HARMONIZED',
                           minimumValidPixelFraction=.60, cloudDropThreshold=.10,
                           maximumNeighborGapDays=60, ndviDecimals=4):
    """Build the retrospective, field-level filtered NDVI collection."""
    import ee
    from .temporalFiltering import filterInvalidAcquisitions
    geoJson = parseGeoJson(fieldGeometry)
    fieldPolygon = ee.Geometry(geoJson)
    utmCrs = getFieldUtmEpsg(geoJson)
    fieldPolygonUtm = fieldPolygon.transform(utmCrs, 1)
    sowingDate, startDate, endDate = calculateAcquisitionDateRange(
        sowingDate, startDaysAfterSowing, endDaysAfterSowing, includeFinalDay)
    reflectanceCollection = getSentinel2Collection(fieldPolygon, startDate, endDate,
        collectionId=collectionId, maximumCloudCoverage=maximumCloudCoverage,
        spatialResolution=spatialResolution, qa60Policy=qa60Policy)

    def prepareNdviImage(image):
        image = ee.Image(image)
        ndviImage = calculateNdvi(image, decimals=ndviDecimals)
        fieldMask = ee.Image.constant(1).clip(fieldPolygonUtm).mask()
        ndviImage = ndviImage.updateMask(fieldMask)
        daysAfterSowing = image.date().difference(sowingDate, 'day').toInt()
        sign = ee.String(ee.Algorithms.If(daysAfterSowing.lt(0), 'm', 'p'))
        bandName = (ee.String('DAS_').cat(sign).cat(daysAfterSowing.abs().format('%03d'))
                    .cat('_').cat(image.date().format('YYYY_MM_dd')).cat('_')
                    .cat(ee.Number(image.get('system:time_start')).format('%.0f')))
        return ndviImage.rename(bandName).set({**getImageTemporalProperties(image, sowingDate),
                                             'spatialResolution':spatialResolution, 'crs':utmCrs})

    ndviCollection = reflectanceCollection.map(prepareNdviImage).sort('system:time_start')
    filteredCollection, filteredSeries, rejectedTimestamps = filterInvalidAcquisitions(
        imageCollection=ndviCollection, regionGeometry=fieldPolygonUtm,
        fieldGeometry=fieldPolygonUtm, spatialResolution=spatialResolution,
        useMedian=True, cloudDropThreshold=cloudDropThreshold,
        maximumNeighborGapDays=maximumNeighborGapDays,
        minimumValidPixelFraction=minimumValidPixelFraction)
    return filteredCollection, ndviCollection, fieldPolygonUtm, filteredSeries, rejectedTimestamps, utmCrs


def buildNdviStack(ndviCollection):
    """Stack acquisitions with timestamp-based band names, as in the original."""
    import ee
    def renameWithDate(image):
        image = ee.Image(image)
        return image.rename(ee.Date(image.get('system:time_start')).format('YYYY-MM-dd_HH-mm-ss'))
    stack = ee.ImageCollection(ndviCollection).map(renameWithDate).toBands()
    bandNames = stack.bandNames().getInfo()
    if not bandNames:
        raise ValueError('No valid satellite acquisitions')
    return stack, bandNames


def parseBandDate(bandName):
    match = re.search(r'\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}', str(bandName))
    if match is None:
        raise ValueError(f'Cannot parse acquisition date from {bandName}')
    return pd.to_datetime(match.group(), format='%Y-%m-%d_%H-%M-%S').normalize()


def sampleFieldPixels(ndviStack, fieldGeometry, spatialResolution=20):
    """Use the original sampling grid and Earth Engine's default null handling."""
    return ndviStack.sample(region=fieldGeometry, scale=spatialResolution,
                            geometries=True, tileScale=4).getInfo()


def pixelSamplesToDataFrame(pixelSamples, fieldId, sowingDate):
    """Reconstruct the legacy long table with English column names."""
    sowingDate = pd.Timestamp(sowingDate).normalize()
    rows = []
    for pixelId, feature in enumerate(pixelSamples.get('features', [])):
        coordinates = (feature.get('geometry') or {}).get('coordinates', [])
        if len(coordinates) < 2:
            raise ValueError('Sample is missing coordinates')
        for bandName, ndviValue in feature.get('properties', {}).items():
            if bandName in ('system:index','system:time_start'):
                continue
            date = parseBandDate(bandName)
            rows.append((str(fieldId), date.date(), (date-sowingDate).days, pixelId,
                         coordinates[0],coordinates[1],float(ndviValue) if ndviValue is not None else np.nan))
    return pd.DataFrame(rows, columns=dailyNdviColumns)


def downloadMultibandGeoTiff(ndviStack, fieldGeometry, utmCrs, spatialResolution=20, requestTimeoutSeconds=300):
    """Fallback for failed sample/getInfo calls; synchronous download size limits apply."""
    import requests
    url = ndviStack.unmask(-9999).getDownloadURL({'region':fieldGeometry,'scale':spatialResolution,
                                    'crs':utmCrs,'format':'GEO_TIFF','filePerBand':False})
    response = requests.get(url, timeout=requestTimeoutSeconds)
    response.raise_for_status()
    return response.content


def geoTiffToDataFrame(geoTiffBytes, bandNames, fieldId, sowingDate, fieldGeometry=None):
    """Use the legacy raster pixel numbering, with explicit raster masks.

    The optional geometry mask prevents exporting valid-looking values outside the field.
    The resulting grid and pixel IDs are not guaranteed identical to sample().
    """
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_geom
    from pyproj import Transformer
    sowingDate = pd.Timestamp(sowingDate).normalize()
    rows = []
    with MemoryFile(geoTiffBytes) as memoryFile, memoryFile.open() as raster:
        if len(bandNames) != raster.count:
            raise ValueError('GeoTIFF band count differs from the stack')
        values = raster.read(masked=True)
        rowIndices, columnIndices = np.indices((raster.height, raster.width))
        x, y = rasterio.transform.xy(raster.transform, rowIndices.ravel(), columnIndices.ravel())
        transformer = Transformer.from_crs(raster.crs, 'EPSG:4326', always_xy=True)
        longitude, latitude = transformer.transform(np.asarray(x),np.asarray(y))
        insideField = np.ones(raster.height*raster.width, dtype=bool)
        if fieldGeometry is not None:
            projectedGeometry = transform_geom('EPSG:4326', raster.crs, parseGeoJson(fieldGeometry))
            insideField = geometry_mask([projectedGeometry], out_shape=(raster.height,raster.width),
                                        transform=raster.transform,invert=True).ravel()
        for bandIndex, bandName in enumerate(bandNames):
            date = parseBandDate(bandName)
            bandValues = values[bandIndex].data.ravel().astype(np.float32)
            valid = (~np.ma.getmaskarray(values[bandIndex]).ravel() & np.isfinite(bandValues) & (bandValues != -9999) & insideField)
            pixelIds = np.flatnonzero(valid)
            if len(pixelIds):
                rows.append(pd.DataFrame({'fieldId':str(fieldId),'date':date.date(),
                    'daysAfterSowing':(date-sowingDate).days,'pixelId':pixelIds.astype(np.int32),
                    'longitude':longitude[pixelIds],'latitude':latitude[pixelIds],'ndvi':bandValues[pixelIds]}))
    return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(columns=dailyNdviColumns)


def downloadDailyNdviPolygon(fieldId, fieldGeometry, sowingDate, outputDirectory,
                             useCache=True, validateCacheSchema=True, maximumAttempts=1,
                             retryDelaySeconds=0, requestTimeoutSeconds=300,
                             allowRasterFallback=True, **acquisitionParameters):
    """Download one field or return its existing cache path without contacting EE.

    A valid footer does not verify geometry, sowing date, or acquisition settings.
    Call with useCache=False only for an explicitly invalidated field.
    """
    outputPath = getDailyNdviPolygonParquetPath(fieldId, outputDirectory)
    if useCache and isDailyNdviCacheValid(fieldId, outputDirectory, validateCacheSchema):
        return {'fieldId':str(fieldId),'status':'cached','path':str(outputPath),'method':None,'error':None}
    spatialResolution = acquisitionParameters.get('spatialResolution',20)
    collection, _, fieldPolygonUtm, _, _, utmCrs = getFieldNdviCollection(fieldGeometry, sowingDate, **acquisitionParameters)
    stack, bandNames = buildNdviStack(collection)
    pixelSamples, sampleError = None, None
    if maximumAttempts < 1:
        raise ValueError('maximumAttempts must be at least 1')
    for attempt in range(maximumAttempts):
        try:
            pixelSamples = sampleFieldPixels(stack, fieldPolygonUtm, spatialResolution)
            break
        except Exception as error:
            sampleError = error
            if any(pattern in str(error) for pattern in ('accumulating over 5000 elements','Unable to find a crs','Too many concurrent aggregations')):
                break
            if attempt + 1 < maximumAttempts and retryDelaySeconds:
                time.sleep(retryDelaySeconds)
    method = 'sample'
    if pixelSamples is None:
        if not allowRasterFallback:
            raise RuntimeError('Pixel sampling failed') from sampleError
        method = 'geotiff'
        geoTiffBytes = downloadMultibandGeoTiff(stack, fieldPolygonUtm, utmCrs, spatialResolution, requestTimeoutSeconds)
        dataFrame = geoTiffToDataFrame(geoTiffBytes, bandNames, fieldId, sowingDate, fieldGeometry)
    else:
        dataFrame = pixelSamplesToDataFrame(pixelSamples, fieldId, sowingDate)
    if dataFrame.empty:
        raise ValueError('No valid pixel observations')
    writeParquetFile(dataFrame, outputPath)
    return {'fieldId':str(fieldId),'status':'downloaded','path':str(outputPath),'method':method,'error':None}


def downloadAllDailyNdviPolygons(fields, outputDirectory, earthEngineProject=None,
                                  useCache=True, validateCacheSchema=True, maximumWorkers=5,
                                  forceFieldIds=(), **acquisitionParameters):
    """Check cache locally, initialize EE only when necessary, report failures by field.

    Threads do not impose a hard per-field timeout on Earth Engine requests.
    Existing files are replaced only after a successful download and write.
    """
    from tqdm.auto import tqdm
    records, pendingFields = [], []
    forced = set(map(str,forceFieldIds))
    fieldIds = fields['fieldId'].astype(str)
    if fieldIds.duplicated().any():
        raise ValueError('Duplicate field IDs would create conflicting outputs')
    for row in fields.itertuples(index=False):
        fieldId = str(row.fieldId)
        if useCache and fieldId not in forced and isDailyNdviCacheValid(fieldId, outputDirectory, validateCacheSchema):
            records.append({'fieldId':fieldId,'status':'cached','path':str(getDailyNdviPolygonParquetPath(fieldId,outputDirectory)),'method':None,'error':None})
        else:
            pendingFields.append(row)
    if pendingFields:
        if not earthEngineProject:
            raise ValueError('Set earthEngineProject before downloading missing fields')
        import ee
        ee.Initialize(project=earthEngineProject)
        with ThreadPoolExecutor(max_workers=maximumWorkers) as executor:
            tasks = {executor.submit(downloadDailyNdviPolygon, row.fieldId, row.polygonGeoJson, row.sowingDate,
                        outputDirectory, useCache=False, validateCacheSchema=validateCacheSchema,
                        **acquisitionParameters):str(row.fieldId) for row in pendingFields}
            for future in tqdm(as_completed(tasks),total=len(tasks),desc='Downloading NDVI',unit='field'):
                try:
                    records.append(future.result())
                except Exception as error:
                    records.append({'fieldId':tasks[future],'status':'failed','path':None,'method':None,
                                    'error':f'{type(error).__name__}: {error}'})
    return pd.DataFrame(records, columns=['fieldId','status','path','method','error']).sort_values('fieldId').reset_index(drop=True)
