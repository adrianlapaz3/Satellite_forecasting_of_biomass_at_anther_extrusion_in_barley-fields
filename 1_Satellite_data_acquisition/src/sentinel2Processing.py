"""Sentinel-2 selection and reflectance preparation."""


def calculateAcquisitionDateRange(sowingDate, startDaysAfterSowing=-10, endDaysAfterSowing=160, includeFinalDay=False):
    """Legacy filterDate uses an exclusive end; opt in to include DAS 160."""
    import ee
    sowingDate = ee.Date(sowingDate)
    return sowingDate, sowingDate.advance(startDaysAfterSowing, 'day'), sowingDate.advance(endDaysAfterSowing + int(includeFinalDay), 'day')


def maskCloudsAndCirrus(satelliteImage, spatialResolution=20, useReprojection=True, qa60Policy='legacy'):
    """Apply QA60. Manuscript mode treats masked QA60 pixels as unflagged.

    Legacy mode preserves the original unconditional mask, including missing QA60.
    """
    import ee
    if qa60Policy not in ('legacy','allowMissingQa60'):
        raise ValueError('Unsupported QA60 policy')
    satelliteImage = ee.Image(satelliteImage)
    qa60Band = satelliteImage.select('QA60')
    if qa60Policy == 'allowMissingQa60':
        qa60Band = qa60Band.unmask(0)
    clearMask = qa60Band.bitwiseAnd(1 << 10).eq(0).And(qa60Band.bitwiseAnd(1 << 11).eq(0))
    reflectance = satelliteImage.select(['B4','B8']).divide(10000).updateMask(clearMask)
    if useReprojection:
        reflectance = reflectance.resample('bilinear').reproject(crs=satelliteImage.select('B4').projection(), scale=spatialResolution)
    return reflectance.copyProperties(satelliteImage, ['system:time_start','CLOUDY_PIXEL_PERCENTAGE'])


def getSentinel2Collection(fieldGeometry, startDate, endDate, collectionId='COPERNICUS/S2_SR_HARMONIZED', maximumCloudCoverage=40, spatialResolution=20, qa60Policy='legacy'):
    import ee
    return (ee.ImageCollection(collectionId).filterBounds(fieldGeometry).filterDate(startDate,endDate)
            .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', maximumCloudCoverage)).select(['B4','B8','QA60'])
            .map(lambda image: maskCloudsAndCirrus(image, spatialResolution, qa60Policy=qa60Policy)))


def getImageTemporalProperties(satelliteImage, sowingDate):
    import ee
    imageDate = ee.Date(satelliteImage.get('system:time_start'))
    return {'date': imageDate.format('YYYY-MM-dd'), 'system:time_start': satelliteImage.get('system:time_start'), 'daysAfterSowing': imageDate.difference(ee.Date(sowingDate),'day').toInt()}
