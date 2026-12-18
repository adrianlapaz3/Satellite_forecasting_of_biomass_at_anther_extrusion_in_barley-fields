"""Recover observed weekly NDVI and describe availability without fitting filters."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

weeklyNdviColumns = ['pixelId', 'weeklyBin', 'ndvi', 'isInterpolated']
weeklyNdviSuffix = '_weeklyNdviPolygon.parquet'
encoderBins = tuple(range(9))
referenceBins = tuple(range(21))
sourceBins = tuple(range(22))


def loadFieldPartitions(partitionDirectory):
    """Read and verify the frozen 2.1 assignment, without recreating partitions."""
    from .dataSplitting import assignmentDigest
    directory = Path(partitionDirectory)
    manifest = json.loads((directory / 'partitionConfiguration.json').read_text(encoding='utf-8'))
    partitions = pd.read_parquet(directory / 'fieldPartitions.parquet')
    required = {'fieldId', 'growingSeason', 'partition', 'spatialGroupId', 'sowingDate', 'source'}
    if not required.issubset(partitions.columns):
        raise ValueError(f'Missing partition columns: {sorted(required-set(partitions.columns))}')
    if partitions.fieldId.isna().any() or partitions.fieldId.duplicated().any():
        raise ValueError('Missing or duplicate field identifiers.')
    if len(partitions) != manifest['numberOfFields'] or assignmentDigest(partitions) != manifest['assignmentSha256']:
        raise ValueError('Frozen partition does not match its manifest.')
    configuration = manifest['configuration']
    developmentSeasons = set(configuration['developmentSeasons'])
    testSeasons = set(configuration['testSeasons'])
    if not developmentSeasons or not testSeasons or developmentSeasons & testSeasons:
        raise ValueError('Invalid seasons in the frozen experimental protocol.')
    expected = np.where(partitions.growingSeason.isin(testSeasons), 'test', 'development')
    actual = partitions.partition.replace({'train': 'development', 'validation': 'development'})
    if not np.array_equal(expected, actual) or set(partitions.growingSeason) != developmentSeasons | testSeasons:
        raise ValueError('Invalid temporal partition membership.')
    if configuration.get('partitionPolicy') == 'temporalHoldout2026':
        from .dataSplitting import TEMPORAL_SEASONS, validateTemporalPartitions
        declared = {role: configuration[role + 'Seasons'] for role in TEMPORAL_SEASONS}
        if declared != TEMPORAL_SEASONS:
            raise ValueError('Unexpected temporal protocol.')
        validateTemporalPartitions(partitions)
    partitions['fieldId'] = partitions.fieldId.astype(str)
    if partitions.fieldId.duplicated().any() or not partitions.fieldId.map(lambda x: bool(x) and x == x.strip() and x not in ('.', '..') and '/' not in x and '\\' not in x).all():
        raise ValueError('Invalid field identifiers.')
    return partitions, manifest


def recoverObservedNdvi(weeklyNdvi):
    """Undo historical weekly interpolation; preserve the retrospective QC means.

    The acquisition schema contains exactly 22 bins per stored pixel. Bin 21
    is outside the experiment. This step is not a new cloud or valley filter.
    """
    if not set(weeklyNdviColumns).issubset(weeklyNdvi.columns):
        raise ValueError('Missing weekly NDVI columns.')
    data = weeklyNdvi[weeklyNdviColumns].copy()
    if data.empty:
        raise ValueError('Empty weekly NDVI file.')
    for name in weeklyNdviColumns:
        data[name] = pd.to_numeric(data[name], errors='raise')
    if not np.isfinite(data.pixelId).all() or not data.pixelId.ge(0).all() or not data.pixelId.mod(1).eq(0).all():
        raise ValueError('Invalid pixel identifiers.')
    if not data.weeklyBin.isin(sourceBins).all():
        raise ValueError('Unexpected weekly bin.')
    if not data.isInterpolated.isin([0, 1]).all():
        raise ValueError('Invalid interpolation flags.')
    if data.duplicated(['pixelId', 'weeklyBin']).any():
        raise ValueError('Duplicate pixel-bin observations.')
    if not data.groupby('pixelId', sort=False).size().eq(len(sourceBins)).all():
        raise ValueError('Expected 22 source bins per stored pixel.')
    if np.isinf(data.ndvi).any() or not data.ndvi.dropna().between(-1, 1).all():
        raise ValueError('Nonphysical NDVI values; inspect source rather than silently clipping.')
    data = data.loc[data.weeklyBin.isin(referenceBins)].copy()
    data['wasPreviouslyInterpolated'] = data.isInterpolated.eq(1)
    data['ndviObserved'] = data.ndvi.mask(data.wasPreviouslyInterpolated).astype(np.float32)
    return data[['pixelId', 'weeklyBin', 'ndviObserved', 'wasPreviouslyInterpolated']].sort_values(['pixelId', 'weeklyBin']).reset_index(drop=True)


def splitNdviWindows(observedNdvi):
    """Return independent copies of the nine encoder and 21 reference bins."""
    return (observedNdvi.loc[observedNdvi.weeklyBin.isin(encoderBins)].copy(),
            observedNdvi.loc[observedNdvi.weeklyBin.isin(referenceBins)].copy())


def summarizeObservedNdvi(observedNdvi, minimumObservedEncoderBins=2):
    """Summarize one field; observation counts are descriptive, not exclusions."""
    if not 1 <= minimumObservedEncoderBins <= len(encoderBins):
        raise ValueError('Invalid minimum number of observed encoder bins.')
    observed = observedNdvi.pivot(index='pixelId', columns='weeklyBin', values='ndviObserved').reindex(columns=referenceBins)
    mask = observed.notna().to_numpy()
    counts = mask[:, :9].sum(axis=1)
    numberOfPixels = len(observed)
    patterns = (~mask[:, :9]).astype(np.int16) @ (2 ** np.arange(9, dtype=np.int16))
    patternCounts = np.bincount(patterns, minlength=512)
    summary = {'numberOfPixels': numberOfPixels, 'numberOfObservedEncoderBins': int(counts.sum()),
               'numberOfObservedDecoderBins': int(mask[:, 9:].sum()),
               'numberOfPixelsMeetingInitialMinimum': int((counts >= minimumObservedEncoderBins).sum()),
               'numberOfPixelsWithCompleteEncoder': int((counts == 9).sum()),
               'numberOfPixelsWithNoDecoderObservations': int((~mask[:, 9:].any(axis=1)).sum()),
               'numberOfPreviouslyInterpolatedBins': int(observedNdvi.wasPreviouslyInterpolated.sum())}
    byBin = pd.DataFrame({'weeklyBin': referenceBins, 'numberOfPixels': numberOfPixels,
                          'numberOfObservedValues': mask.sum(axis=0),
                          'numberOfPreviouslyInterpolatedValues': observedNdvi.groupby('weeklyBin').wasPreviouslyInterpolated.sum().reindex(referenceBins).to_numpy()})
    byCount = pd.DataFrame({'numberOfObservedEncoderBins': range(10), 'numberOfPixels': np.bincount(counts, minlength=10)})
    byPattern = pd.DataFrame({'missingPatternCode': np.flatnonzero(patternCounts), 'numberOfPixels': patternCounts[patternCounts>0]})
    return summary, byBin, byCount, byPattern


def inspectFieldWeeklyNdvi(task):
    """Read one source file only and return compact diagnostic tables."""
    fieldId, growingSeason, partition, source, path, minimum = task
    meta = {'fieldId': fieldId, 'growingSeason': growingSeason, 'partition': partition, 'source': source}
    if not Path(path).is_file():
        return {**meta, 'status': 'missingInput', 'error': str(path)}, None, None, None
    try:
        data = recoverObservedNdvi(pd.read_parquet(path, columns=weeklyNdviColumns))
        summary, *tables = summarizeObservedNdvi(data, minimum)
        for table in tables:
            for key, value in meta.items():
                table[key] = value
        return {**meta, 'status': 'readable', 'error': None, **summary}, *tables
    except Exception as error:
        return {**meta, 'status': 'invalidInput', 'error': f'{type(error).__name__}: {error}'}, None, None, None


def assessInitialAvailability(partitions, weeklyNdviDirectory, minimumObservedEncoderBins=2,
                              maximumWorkers=8, showProgress=True):
    """Inspect every assigned field, preserve membership, and aggregate in bounded memory."""
    if maximumWorkers < 1:
        raise ValueError('maximumWorkers must be positive.')
    tasks = [(str(row.fieldId), int(row.growingSeason), row.partition, row.source,
              str(Path(weeklyNdviDirectory) / f'{row.fieldId}{weeklyNdviSuffix}'), minimumObservedEncoderBins)
             for row in partitions.itertuples(index=False)]
    fields, bins, counts, patterns = [], [], [], []
    # Only compact summaries leave workers; never concatenate all pixel-level files.
    def collect(results):
        for summary, byBin, byCount, byPattern in tqdm(results, total=len(tasks), desc='Weekly NDVI availability', unit='field', disable=not showProgress):
            fields.append(summary)
            if byBin is not None:
                bins.append(byBin)
                counts.append(byCount)
                patterns.append(byPattern)
    if maximumWorkers == 1:
        collect(map(inspectFieldWeeklyNdvi, tasks))
    else:
        with ProcessPoolExecutor(max_workers=maximumWorkers) as executor:
            collect(executor.map(inspectFieldWeeklyNdvi, tasks, chunksize=4))
    fieldSummary = pd.DataFrame(fields)
    if set(fieldSummary.fieldId) != set(partitions.fieldId.astype(str)) or len(fieldSummary) != len(partitions):
        raise AssertionError('A field was lost during diagnostics.')
    def concatenate(tables, keys):
        if not tables:
            return pd.DataFrame(columns=['fieldId', 'growingSeason', 'partition', 'source', *keys])
        return pd.concat(tables, ignore_index=True)
    return (fieldSummary, concatenate(bins, ['weeklyBin','numberOfPixels','numberOfObservedValues','numberOfPreviouslyInterpolatedValues']),
            concatenate(counts, ['numberOfObservedEncoderBins','numberOfPixels']),
            concatenate(patterns, ['missingPatternCode','numberOfPixels']))


# Stage B–D: crop-domain rules, IQR treatment, and final observed inputs.
from .cropDomainFiltering import (
    applyHighEarlyNdviFilter, applyLowLateNdviFilter, applyLowEarlyNdviFilter,
    evaluateEarlyNdviThresholds, summarizeThresholdEvaluation, selectEarlyNdviThreshold,
    outsideDomain, classifyCropDomain,
)
from .ndviOutlierDetection import estimateIqrThresholds, classifyNdviOutliers, longestConsecutiveFlags


def readObservedField(fieldId, weeklyNdviDirectory):
    path = Path(weeklyNdviDirectory) / f'{fieldId}{weeklyNdviSuffix}'
    return recoverObservedNdvi(pd.read_parquet(path, columns=weeklyNdviColumns))


def observedMatrix(observed):
    matrix = observed.pivot(index='pixelId', columns='weeklyBin', values='ndviObserved').reindex(columns=referenceBins)
    return matrix.index.to_numpy(), matrix.to_numpy(dtype=np.float32)


def fitCleaningParameters(trainingFields, weeklyNdviDirectory, configuration, showProgress=True):
    """Fit from a TRAIN-only field table. Reusable with four-season LOYO subsets.

    Uses exact pixel-weighted quantiles, retaining one bin's values per list.
    F1/F2 define the retrospective crop population; F1/F3 define the early alternative.
    """
    if trainingFields.empty or not trainingFields.partition.eq('train').all() or trainingFields.fieldId.duplicated().any():
        raise ValueError('Cleaning parameters require unique training fields only.')
    cfg = configuration
    if cfg['cropDomainMode'] not in ('retrospective', 'early'):
        raise ValueError('Invalid crop-domain mode.')
    if cfg['minimumObservedEncoderBins'] != 2:
        raise ValueError('This protocol fixes the minimum at two observed encoder bins.')
    records = []
    for row in tqdm(trainingFields.itertuples(index=False), total=len(trainingFields), disable=not showProgress, desc='Fit F3 using training fields'):
        _, reference = observedMatrix(readObservedField(row.fieldId, weeklyNdviDirectory))
        records.append(evaluateEarlyNdviThresholds(reference[:, :9], reference, cfg['earlyThresholdCandidates'], cfg['highEarlyThreshold'], cfg['lowLateThreshold']).assign(growingSeason=row.growingSeason, fieldId=str(row.fieldId)))
    thresholdCounts = pd.concat(records, ignore_index=True)
    thresholdEvaluation = summarizeThresholdEvaluation(thresholdCounts.drop(columns=['growingSeason','fieldId']))
    threshold = selectEarlyNdviThreshold(thresholdEvaluation, cfg['minimumF3Capture'], cfg['maximumF3ExtraExclusion'])
    # Exclude entire non-crop trajectories before fitting either set of fences.
    # In retrospective mode this population is conditional on F2.
    samples = [[] for _ in referenceBins]
    for row in tqdm(trainingFields.itertuples(index=False), total=len(trainingFields), disable=not showProgress, desc='Fit training IQR bounds'):
        _, reference = observedMatrix(readObservedField(row.fieldId, weeklyNdviDirectory))
        _, _, _, population = classifyCropDomain(reference, cfg, threshold)
        valid = np.isfinite(reference) & (reference >= cfg['minimumNdvi']) & (reference <= cfg['maximumNdvi'])
        # Keep the historical minimum-count condition for fitting the fences.
        population &= valid[:, :9].sum(axis=1) >= cfg['minimumObservedEncoderBins']
        for i in referenceBins:
            values = reference[population & valid[:, i], i]
            if len(values): samples[i].append(values.copy())
    # Fit exact per-bin quantiles. Early thresholds are identical by construction.
    bounds = estimateIqrThresholds([np.concatenate(x) if x else np.empty(0) for x in samples], cfg['moderateIqrMultiplier'], cfg['severeIqrMultiplier'], cfg['minimumIqrFitValues'])
    return {'selectedEarlyThreshold': threshold, 'thresholdEvaluation':thresholdEvaluation,
            'thresholdCounts':thresholdCounts, 'encoderThresholds':bounds.iloc[:9].copy(),
            'referenceThresholds':bounds.copy(), 'fitFieldIds':sorted(trainingFields.fieldId.astype(str)),
            'fitSeasons':sorted(map(int, trainingFields.growingSeason.unique())), 'configuration':dict(cfg)}


def cleanObservedField(observed, partition, fitted):
    """Apply frozen rules; retain all pixel IDs, raw values and atomic flags.

    Retrospective mode defines a crop-compatible population using F1/F2 before
    observation screening. Early mode uses F1/F3 instead. The same observation-level rules apply to
    the decoder in every partition. Nonnegative observed decoder targets before
    model-range and IQR screening remain available for sensitivity analysis.
    """
    if partition not in ('train', 'validation', 'test'):
        raise ValueError('Invalid partition.')
    cfg = fitted['configuration']
    pixelIds, reference = observedMatrix(observed)
    f1, f2, f3, cropKeep = classifyCropDomain(reference, cfg, fitted['selectedEarlyThreshold'])
    # Excluded trajectories do not enter observation-level screening at all.
    cropReference = np.where(cropKeep[:, None], reference, np.nan)
    negative = np.isfinite(cropReference) & (cropReference < 0.)
    screened = np.where(negative, np.nan, cropReference)
    encoder = screened[:, :9]
    domain, moderate, severe = classifyNdviOutliers(screened, fitted['referenceThresholds'], cfg['minimumNdvi'], cfg['maximumNdvi'])
    encoderFlags = classifyNdviOutliers(encoder, fitted['encoderThresholds'], cfg['minimumNdvi'], cfg['maximumNdvi'])
    for entire, early in zip((domain, moderate, severe), encoderFlags):
        entire[:, :9] = early
    flagged = negative | domain | moderate | severe
    encoderCleaned = np.where(flagged[:, :9], np.nan, encoder)
    earlyObserved = np.isfinite(encoderCleaned).sum(axis=1)
    earlyFlagCount = flagged[:, :9].sum(axis=1)
    earlyLongestRun = longestConsecutiveFlags(flagged[:, :9])
    exceedsEarlyRule = (earlyFlagCount / 9 > cfg['maximumFlaggedFraction']) | (earlyLongestRun > cfg['maximumConsecutiveFlags'])
    developmentRejected = exceedsEarlyRule & (partition != 'test')
    eligible = cropKeep & (earlyObserved >= cfg['minimumObservedEncoderBins']) & ~developmentRejected
    decoder = screened[:, 9:].copy()
    decoder[flagged[:, 9:]] = np.nan
    hasTarget = np.isfinite(decoder).any(axis=1)
    cleaned = np.column_stack([encoderCleaned, decoder])
    # All masks remain available even for ineligible trajectories.
    result = observed.set_index(['pixelId','weeklyBin']).reindex(pd.MultiIndex.from_product([pixelIds, referenceBins], names=['pixelId','weeklyBin'])).reset_index()
    result['isNegativeNdvi'] = negative.ravel()
    result['isOutsideModelNdviRange'] = domain.ravel()
    result['isModerateOutlier'] = moderate.ravel()
    result['isSevereOutlier'] = severe.ravel()
    result['ndviCleaned'] = cleaned.ravel().astype(np.float32)
    targetMask = np.zeros(reference.shape, dtype=bool)
    targetMask[:, 9:] = np.isfinite(decoder)
    result['isReferenceTarget'] = targetMask.ravel()
    # Keep the previous strict-mask name as an alias for downstream compatibility.
    result['isReferenceTargetStrict'] = targetMask.ravel()
    unfilteredTargetMask = np.zeros(reference.shape, dtype=bool)
    unfilteredTargetMask[:, 9:] = np.isfinite(screened[:, 9:])
    result['isReferenceTargetUnfiltered'] = unfilteredTargetMask.ravel()
    eligibility = pd.DataFrame(dict(pixelId=pixelIds, f1Status=f1, f2Status=f2, f3Status=f3,
        isCropDomainEligible=cropKeep,
        numberOfObservedEncoderBins=earlyObserved, numberOfFlaggedEncoderBins=earlyFlagCount,
        longestFlaggedEncoderRun=earlyLongestRun, exceedsEncoderFlagRule=exceedsEarlyRule,
        isForecastEligible=eligible, numberOfObservedDecoderBins=np.isfinite(decoder).sum(axis=1),
        hasReferenceTarget=hasTarget,
        numberOfUnfilteredDecoderBins=unfilteredTargetMask[:, 9:].sum(axis=1)))
    # Eligibility for supervised training/evaluation is a separate label, not
    # the population for which a forecast can be issued.
    eligibility['isSupervisedEligible'] = eligible & hasTarget
    return result, eligibility


def summarizeCleanedField(cleaned, eligibility):
    pixelIds, values = observedMatrix(cleaned.rename(columns={'ndviObserved':'ndviOriginal','ndviCleaned':'ndviObserved'}))
    keep = eligibility.set_index('pixelId').loc[pixelIds,'isForecastEligible'].to_numpy()
    eligibleValues = values[keep]
    available = np.isfinite(eligibleValues)
    counts = available[:, :9].sum(axis=1)
    patterns = (~available[:, :9]).astype(np.int16) @ (2 ** np.arange(9, dtype=np.int16))
    patternCounts = np.bincount(patterns, minlength=512)
    f1 = eligibility.f1Status.eq(outsideDomain)
    f3 = eligibility.f3Status.eq(outsideDomain)
    summary = dict(numberOfPixels=len(eligibility), numberOfF1Outside=int(f1.sum()), numberOfF3Outside=int(f3.sum()),
        numberOfCropExcluded=int((~eligibility.isCropDomainEligible).sum()), numberOfCropDomainPixels=int(eligibility.isCropDomainEligible.sum()), numberOfF1Unknown=int(eligibility.f1Status.eq('insufficientEvidence').sum()),
        numberOfF3Unknown=int(eligibility.f3Status.eq('insufficientEvidence').sum()),
        numberOfF2Outside=int(eligibility.f2Status.eq(outsideDomain).sum()) if eligibility.f2Status.ne('notApplied').any() else None,
        numberBelowMinimum=int((eligibility.isCropDomainEligible & eligibility.numberOfObservedEncoderBins.lt(2)).sum()),
        numberExceedingEncoderFlagRule=int(eligibility.exceedsEncoderFlagRule.sum()),
        numberForecastEligible=int(keep.sum()), numberSupervisedEligible=int(eligibility.isSupervisedEligible.sum()),
        numberWithUnfilteredDecoderTarget=int((keep & eligibility.numberOfUnfilteredDecoderBins.gt(0).to_numpy()).sum()),
        numberCompleteEncoder=int((counts==9).sum()), numberAtLeastEight=int((counts>=8).sum()), numberAtLeastSeven=int((counts>=7).sum()))
    byBin = pd.DataFrame(dict(weeklyBin=referenceBins, numberOfPixels=int(keep.sum()), numberOfObservedValues=available.sum(axis=0)))
    byCount = pd.DataFrame(dict(numberOfObservedEncoderBins=range(10), numberOfPixels=np.bincount(counts,minlength=10)))
    byPattern = pd.DataFrame(dict(missingPatternCode=np.flatnonzero(patternCounts), numberOfPixels=patternCounts[patternCounts>0]))
    flags = cleaned.groupby('weeklyBin')[['isNegativeNdvi','isOutsideModelNdviRange','isModerateOutlier','isSevereOutlier']].sum().reset_index()
    flags['numberOfPixels'] = int(eligibility.isCropDomainEligible.sum())
    flags['numberOfStoredPixels'] = len(eligibility)
    return summary, byBin, byCount, byPattern, flags


def inspectCleanedField(task):
    row, root, fitted, output = task
    meta = {key:row[key] for key in ('fieldId','growingSeason','partition','source')}
    observed = readObservedField(row['fieldId'],root)
    cleaned, eligibility = cleanObservedField(observed, row['partition'], fitted)
    summary, *tables = summarizeCleanedField(cleaned, eligibility)
    if output is not None:
        cleaned.to_parquet(Path(output)/'observedNdvi'/f"{row['fieldId']}_cleanedNdvi.parquet", index=False, compression='zstd')
        eligibility.to_parquet(Path(output)/'trajectoryEligibility'/f"{row['fieldId']}_eligibility.parquet", index=False, compression='zstd')
    return {**meta, 'status':'readable', **summary}, [table.assign(**meta) for table in tables]


def applyCleaningToFields(partitions, fieldSummary, weeklyNdviDirectory, fitted, outputDirectory=None, maximumWorkers=8, showProgress=True, assignmentSha256=None):
    """Run per-field cleaning. Optional immutable staged export, no source writes."""
    import tempfile
    import os
    import shutil
    from .dataSplitting import assignmentDigest
    if maximumWorkers < 1: raise ValueError('maximumWorkers must be positive.')
    if assignmentSha256 is not None and assignmentDigest(partitions) != assignmentSha256:
        raise ValueError('Partition digest mismatch.')
    inventory = partitions[['fieldId','growingSeason','partition','source']].merge(fieldSummary[['fieldId','status','error']], on='fieldId', how='left', validate='one_to_one')
    if inventory.status.isna().any() or len(inventory)!=len(fieldSummary): raise ValueError('Inventory mismatch.')
    if not set(fitted['fitFieldIds']).issubset(set(inventory.loc[inventory.partition.eq('train'),'fieldId'])): raise ValueError('Nontraining fit field.')
    readable = inventory.loc[inventory.status.eq('readable')]
    if readable.empty: raise ValueError('No readable fields.')
    destination = Path(outputDirectory) if outputDirectory is not None else None
    staging = None
    if destination is not None:
        if destination.exists(): raise FileExistsError(f'Use a new output directory: {destination}')
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix='.cleaning-',dir=destination.parent))
        for name in ('observedNdvi','trajectoryEligibility'): (staging/name).mkdir()
    # Pass a compact fit object to workers, not the per-field calibration table.
    parameters = {key:fitted[key] for key in ('configuration','selectedEarlyThreshold','encoderThresholds','referenceThresholds')}
    tasks = [(row,str(weeklyNdviDirectory),parameters,str(staging) if staging else None) for row in readable.to_dict('records')]
    summaries = inventory.loc[~inventory.status.eq('readable')].to_dict('records')
    collected = [[],[],[],[]]
    def consume(iterator):
        for summary,tables in tqdm(iterator,total=len(tasks),disable=not showProgress,desc='Apply frozen NDVI cleaning',unit='field'):
            summaries.append(summary)
            for group,table in zip(collected,tables): group.append(table)
    try:
        if maximumWorkers==1: consume(map(inspectCleanedField,tasks))
        else:
            with ProcessPoolExecutor(max_workers=maximumWorkers) as executor:
                consume(executor.map(inspectCleanedField,tasks,chunksize=4))
        summary = pd.DataFrame(summaries).sort_values(['growingSeason','fieldId']).reset_index(drop=True)
        if len(summary)!=len(partitions) or set(summary.fieldId)!=set(partitions.fieldId): raise AssertionError('Field lost.')
        tables = [pd.concat(group,ignore_index=True) for group in collected]
        if staging is not None:
            for name,table in zip(('cleanedFieldSummary','cleanedBinSummary','cleanedCountSummary','cleanedPatternSummary','outlierFlagSummary'),[summary,*tables]): table.to_csv(staging/f'{name}.csv',index=False)
            for name in ('thresholdEvaluation','thresholdCounts','encoderThresholds','referenceThresholds'): fitted[name].to_csv(staging/f'{name}.csv',index=False)
            manifest = {key:fitted[key] for key in ('configuration','selectedEarlyThreshold','fitFieldIds','fitSeasons')}
            manifest.update(assignmentSha256=assignmentDigest(partitions),qualityControl='retrospective',stage='observedCleanedNotImputed', protocolVersion=3,decoderTreatment="sameFrozenRangeAndIqrAllPartitions",numberOfFields=len(partitions),numberOfReadableFields=len(readable))
            (staging/'cleaningConfiguration.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
            os.rename(staging,destination)
        return summary,*tables
    finally:
        if staging is not None and staging.exists(): shutil.rmtree(staging)
