"""Build aligned NDVI and auxiliary inputs without changing frozen partitions."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from .auxiliaryInputNormalization import fitNormalization, applyNormalization
from .gapFilling import methodNames

availableWeatherPredictors = [
    'meanTemperature', 'precipitation', 'solarRadiation', 'photoperiodHours',
    'cumulativePrecipitation', 'cumulativeGrowingDegreeDays',
    'photothermalQuotient', 'photoperiodThermalProduct',
]
selectedWeatherPredictors = availableWeatherPredictors[:-1]
selectedStaticDescriptors = ['utmEasting', 'utmNorthing', 'sowingDayOfYear']
encoderBins = list(range(9))
decoderBins = list(range(9, 21))
experimentFeatures = {
    'E1': ['ndvi'],
    'E2': ['ndvi', *selectedStaticDescriptors],
    'E3': ['ndvi', *selectedWeatherPredictors],
    'E4': ['ndvi', *selectedStaticDescriptors, *selectedWeatherPredictors],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def readJson(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def fingerprintSourceFiles(paths):
    """Hash named upstream manifests and tables without loading them into memory."""
    fingerprints = {}
    for name, path in paths.items():
        digest = hashlib.sha256()
        with Path(path).open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        fingerprints[name] = digest.hexdigest()
    return fingerprints


def verifyFieldMetadata(table, partitions, name, complete=False, unique=False):
    table = table.copy()
    require(table.fieldId.notna().all(), f'{name}: missing field ID.')
    table['fieldId'] = table.fieldId.astype(str)
    if unique:
        require(not table.fieldId.duplicated().any(), f'{name}: duplicate field ID.')
    require(set(table.fieldId) <= set(partitions.fieldId), f'{name}: unknown field ID.')
    if complete:
        require(set(table.fieldId) == set(partitions.fieldId), f'{name}: missing field IDs.')
    expected = partitions.set_index('fieldId').loc[table.fieldId]
    for column in ('growingSeason', 'partition'):
        require(np.array_equal(table[column].to_numpy(), expected[column].to_numpy()),
                f'{name}: {column} differs from frozen assignment.')
    return table


def loadForecastingSources(partitionDirectory, reconstructionDirectory, auxiliaryDirectory, expectedMode='retrospective'):
    from .dataCleaning import loadFieldPartitions
    partitionRoot = Path(partitionDirectory)
    ndviRoot, auxRoot = Path(reconstructionDirectory), Path(auxiliaryDirectory)
    sourcePaths = {
        'partitionConfiguration': partitionRoot / 'partitionConfiguration.json',
        'fieldPartitions': partitionRoot / 'fieldPartitions.parquet',
        'gapFillingConfiguration': ndviRoot / 'gapFillingConfiguration.json',
        'reconstructionSummary': ndviRoot / 'reconstructionSummary.csv',
        'auxiliaryConfiguration': auxRoot / 'auxiliaryNormalization.json',
        'weeklyWeatherRaw': auxRoot / 'weeklyWeatherRaw.parquet',
        'staticInputsRaw': auxRoot / 'staticInputsRaw.parquet',
        'auxiliaryAvailability': auxRoot / 'auxiliaryAvailability.parquet',
    }
    sourceFileSha256 = fingerprintSourceFiles(sourcePaths)
    partitions, partitionManifest = loadFieldPartitions(partitionRoot)
    ndviManifest = readJson(ndviRoot / 'gapFillingConfiguration.json')
    auxManifest = readJson(auxRoot / 'auxiliaryNormalization.json')
    digest = partitionManifest['assignmentSha256']
    require(ndviManifest['assignmentSha256'] == auxManifest['assignmentSha256'] == digest,
            'Partition digest mismatch across 2.1, 2.3 and 2.4.')
    require(ndviManifest['protocolVersion'] == 1 and ndviManifest['selectedMethod'] in methodNames,
            'Invalid definitive NDVI reconstruction export.')
    require(ndviManifest['experimentConfiguration'].get('reconstructionBounds') == 'empiricalBinMinMax',
            'Expected empirical bin-specific reconstruction bounds.')
    require(ndviManifest['cleaningConfiguration'].get('cropDomainMode') == expectedMode,
            'Unexpected crop-domain configuration.')
    require(ndviManifest['encoderBins'] == auxManifest['encoderBins'] == encoderBins
            and ndviManifest['decoderBins'] == decoderBins and ndviManifest['decoderReconstructed'] is False,
            'Unexpected encoder/decoder schema.')
    require(auxManifest['stage'] == 'preliminary' and auxManifest['finalModelInputs'] is False,
            'Expected preliminary auxiliary export with raw predictors.')
    require(set(ndviManifest['fitSeasons']) == set(partitionManifest['configuration'].get('trainSeasons', partitionManifest['configuration']['developmentSeasons'])),
            'Unexpected NDVI fitting seasons.')
    summary = verifyFieldMetadata(pd.read_csv(ndviRoot / 'reconstructionSummary.csv', dtype={'fieldId': str}),
                                  partitions, 'NDVI summary', complete=True, unique=True)
    readableTrain = set(summary.loc[summary.partition.eq('train') & summary.status.eq('readable'), 'fieldId'])
    require(set(map(str, ndviManifest['fitFieldIds'])) == readableTrain, 'NDVI fit fields are not all readable training fields.')
    require(set(summary.loc[summary.partition.eq('train') & summary.status.eq('readable'), 'growingSeason'])
            == set(ndviManifest['fitSeasons']), 'NDVI fit seasons differ from readable training fields.')
    availability = verifyFieldMetadata(pd.read_parquet(auxRoot / 'auxiliaryAvailability.parquet'), partitions,
                                       'Auxiliary availability', complete=True, unique=True)
    weather = verifyFieldMetadata(pd.read_parquet(auxRoot / 'weeklyWeatherRaw.parquet'), partitions, 'Weather')
    static = verifyFieldMetadata(pd.read_parquet(auxRoot / 'staticInputsRaw.parquet'), partitions, 'Static', complete=True, unique=True)
    validateAuxiliary(weather, static, availability)
    require(fingerprintSourceFiles(sourcePaths) == sourceFileSha256,
            'Upstream manifest or table changed while loading sources.')
    return dict(partitions=partitions, partitionManifest=partitionManifest, ndviManifest=ndviManifest,
                auxiliaryManifest=auxManifest, reconstructionDirectory=ndviRoot, summary=summary,
                availability=availability, weather=weather, static=static,
                sourcePaths=sourcePaths, sourceFileSha256=sourceFileSha256)


def validateAuxiliary(weather, static, availability):
    require(weather.weeklyBin.isin(encoderBins).all() and not weather.duplicated(['fieldId','weeklyBin']).any()
            and weather.groupby('fieldId').size().eq(9).all(), 'Incomplete or duplicate weather encoder bins.')
    require(np.isfinite(weather[availableWeatherPredictors].to_numpy(dtype=float)).all(), 'Nonfinite raw weather.')
    require((weather[['precipitation','cumulativePrecipitation','solarRadiation','cumulativeGrowingDegreeDays']] >= 0).all().all(),
            'Negative raw precipitation, radiation or thermal accumulation.')
    weatherIds = set(availability.loc[availability.weeklyWeatherStatus.eq('readable'), 'fieldId'])
    staticIds = set(availability.loc[availability.staticStatus.eq('readable'), 'fieldId'])
    require(set(weather.fieldId) == weatherIds, 'Weather availability and raw rows disagree.')
    goodStatic = static.loc[static.staticStatus.eq('readable')]
    require(set(goodStatic.fieldId) == staticIds and np.isfinite(goodStatic[selectedStaticDescriptors].to_numpy(dtype=float)).all(),
            'Static availability and raw rows disagree.')
    require(goodStatic.utmCrs.notna().all() and goodStatic.utmCrs.nunique() <= 1, 'Invalid static CRS.')
    for col, expected in [('E2AuxiliaryAvailable',availability.staticStatus.eq('readable')),
                          ('E3AuxiliaryAvailable',availability.weeklyWeatherStatus.eq('readable')),
                          ('E4AuxiliaryAvailable',availability.staticStatus.eq('readable') & availability.weeklyWeatherStatus.eq('readable'))]:
        require(np.array_equal(booleanMask(availability[col], col), expected.to_numpy()), f'Inconsistent {col}.')


def booleanMask(series, name):
    require(series.notna().all() and series.isin([True, False]).all(), f'Invalid boolean mask: {name}.')
    return series.to_numpy(dtype=bool)


def defineCommonPopulation(summary, availability):
    """Keep forecasting and supervised eligibility distinct; audit all four branches."""
    columns = ['fieldId','weeklyWeatherStatus','staticStatus','E2AuxiliaryAvailable','E3AuxiliaryAvailable','E4AuxiliaryAvailable']
    fields = summary.merge(availability[columns], on='fieldId', validate='one_to_one')
    require(len(fields) == len(summary), 'Missing auxiliary availability rows.')
    readable = fields.status.eq('readable')
    for name in ('numberEligible','numberSupervised','numberReconstructed'):
        values = pd.to_numeric(fields[name], errors='raise')
        require(values[readable].notna().all(), f'Missing readable NDVI counts: {name}.')
        values = values.fillna(0)
        require(np.isfinite(values).all() and values.ge(0).all() and values.mod(1).eq(0).all(), f'Invalid {name}.')
        require(values[~readable].eq(0).all(), f'Nonreadable fields have nonzero {name}.')
        fields[name] = values.astype('int64')
    require(fields.numberSupervised.le(fields.numberEligible).all(), 'Supervised count exceeds forecast count.')
    for exp in experimentFeatures:
        available = readable if exp == 'E1' else readable & fields[f'{exp}AuxiliaryAvailable'].astype(bool)
        fields[f'{exp}ForecastPixels'] = fields.numberEligible.where(available, 0)
        fields[f'{exp}SupervisedPixels'] = fields.numberSupervised.where(available, 0)
    fields['commonForecastPixels'] = fields.E4ForecastPixels
    fields['commonSupervisedPixels'] = fields.E4SupervisedPixels
    fields['isCommonForecastField'] = fields.commonForecastPixels.gt(0)
    fields['isCommonSupervisedField'] = fields.commonSupervisedPixels.gt(0)
    fields['isNormalizationFitField'] = fields.partition.eq('train') & fields.isCommonSupervisedField
    return fields


def fitFinalAuxiliary(sources, fields, clipPercentiles=(1,99)):
    """One static row and nine weather rows per common supervised training field."""
    fitIds = set(fields.loc[fields.isNormalizationFitField, 'fieldId'])
    commonIds = set(fields.loc[fields.isCommonForecastField, 'fieldId'])
    require(bool(fitIds), 'No common supervised training fields.')
    weather = sources['weather'].loc[sources['weather'].fieldId.isin(commonIds)].copy()
    static = sources['static'].loc[sources['static'].fieldId.isin(commonIds)].copy()
    wFit = weather.loc[weather.fieldId.isin(fitIds)]
    sFit = static.loc[static.fieldId.isin(fitIds)]
    require(set(wFit.fieldId) == set(sFit.fieldId) == fitIds, 'Normalization fit population mismatch.')
    wNorm = fitNormalization(wFit, selectedWeatherPredictors, clipPercentiles)
    sNorm = fitNormalization(sFit, selectedStaticDescriptors, clipPercentiles)
    w = applyNormalization(weather, wNorm)[['fieldId','growingSeason','partition','weeklyBin',*selectedWeatherPredictors]]
    s = applyNormalization(static, sNorm)[['fieldId','growingSeason','partition',*selectedStaticDescriptors]]
    require(set(w.fieldId) == set(s.fieldId) == commonIds, 'Normalized common field population mismatch.')
    require(np.isfinite(w[selectedWeatherPredictors]).all().all() and np.isfinite(s[selectedStaticDescriptors]).all().all(),
            'Nonfinite normalized inputs.')
    return w, s, dict(weather=wNorm, static=sNorm, fitFieldIds=sorted(fitIds),
                      population='common supervised training fields; equal field weight')


def _orderedWindow(table, ids, bins, name):
    require(not table.duplicated(['pixelId','weeklyBin']).any(), f'{name}: duplicate pixel/bin.')
    require(table.weeklyBin.isin(bins).all() and set(table.pixelId) == set(ids), f'{name}: unexpected pixels or bins.')
    require(len(table) == len(ids)*len(bins) and table.groupby('pixelId').size().eq(len(bins)).all(),
            f'{name}: incomplete windows.')
    return table.sort_values(['pixelId','weeklyBin']).reset_index(drop=True)


def validateFieldWindows(encoder, reference, eligibility, expectedForecast, expectedSupervised, expectedReconstructed):
    """Validate one field and return aligned arrays; no reference imputation."""
    require(eligibility.pixelId.notna().all() and not eligibility.pixelId.duplicated().any(), 'Invalid eligibility pixel IDs.')
    pixels = eligibility.pixelId.to_numpy(dtype=np.float64)
    require(np.isfinite(pixels).all() and (pixels >= 0).all() and (pixels % 1 == 0).all(), 'Noninteger pixel ID.')
    forecast = booleanMask(eligibility.isForecastEligible, 'isForecastEligible')
    supervised = booleanMask(eligibility.isSupervisedEligible, 'isSupervisedEligible')
    require(not (supervised & ~forecast).any(), 'Supervised pixel not forecast eligible.')
    eligible = eligibility.loc[forecast].sort_values('pixelId')
    ids = eligible.pixelId.to_numpy(dtype=np.int64)
    require(len(ids) == expectedForecast and supervised.sum() == expectedSupervised, 'NDVI summary/eligibility mismatch.')
    enc = _orderedWindow(encoder, ids, encoderBins, 'encoder')
    ref = _orderedWindow(reference, ids, decoderBins, 'decoder')
    ndvi = enc.ndviInput.to_numpy(dtype=np.float32).reshape(-1,9)
    observed = enc.ndviCleaned.to_numpy(dtype=np.float32).reshape(-1,9)
    reconstructed = booleanMask(enc.isReconstructed,'isReconstructed').reshape(-1,9)
    require(np.isfinite(ndvi).all() and ((ndvi >= np.float32(.05)) & (ndvi <= 1)).all(), 'Invalid NDVI inputs.')
    require(np.array_equal(reconstructed, np.isnan(observed)) and np.isfinite(observed[~reconstructed]).all(), 'Encoder reconstruction mask mismatch.')
    require(np.array_equal(ndvi[~reconstructed], observed[~reconstructed]), 'Retained encoder observations changed.')
    require((~reconstructed).sum(axis=1).min(initial=9) >= 2 and reconstructed.sum() == expectedReconstructed,
            'Encoder observation count mismatch.')
    require(np.array_equal((~reconstructed).sum(axis=1), eligible.numberOfObservedEncoderBins.to_numpy()), 'Encoder eligibility count mismatch.')
    primary = booleanMask(ref.isReferenceTarget, 'isReferenceTarget').reshape(-1,12)
    unfiltered = booleanMask(ref.isReferenceTargetUnfiltered, 'isReferenceTargetUnfiltered').reshape(-1,12)
    target = ref.ndviCleaned.to_numpy(dtype=np.float32).reshape(-1,12)
    raw = ref.ndviObserved.to_numpy(dtype=np.float32).reshape(-1,12)
    require(np.array_equal(primary,np.isfinite(target)) and np.isnan(target[~primary]).all(), 'Primary reference mask mismatch.')
    require(np.array_equal(unfiltered,np.isfinite(raw)&(raw>=0)) and (raw[unfiltered]<=1).all(), 'Unfiltered reference mask mismatch.')
    require((target[primary]>=np.float32(.05)).all() and (target[primary]<=1).all() and not (primary & ~unfiltered).any(), 'Invalid primary reference.')
    require(np.array_equal(target[primary],raw[primary]), 'Primary reference values changed.')
    if 'wasPreviouslyInterpolated' in ref:
        require(not (booleanMask(ref.wasPreviouslyInterpolated,'wasPreviouslyInterpolated').reshape(-1,12) & unfiltered).any(), 'Historical imputation entered decoder targets.')
    sup = booleanMask(eligible.isSupervisedEligible,'eligible supervised')
    require(np.array_equal(sup, primary.any(axis=1)), 'Supervised mask does not match primary references.')
    require(np.array_equal(primary.sum(axis=1), eligible.numberOfObservedDecoderBins.to_numpy()) and
            np.array_equal(unfiltered.sum(axis=1), eligible.numberOfUnfilteredDecoderBins.to_numpy()), 'Decoder eligibility count mismatch.')
    return dict(pixelId=ids, ndvi=ndvi, encoderObserved=observed, isReconstructed=reconstructed,
                target=target, targetMask=primary, targetUnfiltered=np.where(unfiltered,raw,np.nan).astype(np.float32),
                targetUnfilteredMask=unfiltered, isSupervisedEligible=sup)


def readFieldWindows(root, row):
    root = Path(root)
    fieldId = str(row.fieldId)
    return validateFieldWindows(
        pd.read_parquet(root/'encoderNdvi'/f'{fieldId}_encoderNdvi.parquet'),
        pd.read_parquet(root/'referenceNdvi'/f'{fieldId}_referenceNdvi.parquet'),
        pd.read_parquet(root/'trajectoryEligibility'/f'{fieldId}_eligibility.parquet'),
        row.numberEligible, row.numberSupervised, row.numberReconstructed,
    )


def buildExperimentInput(ndvi, weather, static, experiment, representation='sequential'):
    """Expand field predictors only for the requested pixel batch; preserve feature order."""
    require(experiment in experimentFeatures, 'Unknown experiment.')
    x = np.asarray(ndvi,dtype=np.float32)
    w = np.asarray(weather,dtype=np.float32)
    s = np.asarray(static,dtype=np.float32)
    require(x.ndim == 2 and x.shape[1] == 9 and w.shape == (9,7) and s.shape == (3,), 'Unexpected input dimensions.')
    require(np.isfinite(x).all() and np.isfinite(w).all() and np.isfinite(s).all(), 'Nonfinite model inputs.')
    useStatic, useWeather = experiment in ('E2','E4'), experiment in ('E3','E4')
    if representation == 'sequential':
        blocks = [x[...,None]]
        if useStatic: blocks.append(np.broadcast_to(s,(len(x),9,3)))
        if useWeather: blocks.append(np.broadcast_to(w,(len(x),9,7)))
    elif representation == 'flat':
        blocks = [x]
        if useStatic: blocks.append(np.broadcast_to(s,(len(x),3)))
        if useWeather: blocks.append(np.broadcast_to(w.reshape(-1),(len(x),63)))
    else:
        raise ValueError('Representation must be sequential or flat.')
    return np.concatenate(blocks,axis=-1).astype(np.float32,copy=False)
