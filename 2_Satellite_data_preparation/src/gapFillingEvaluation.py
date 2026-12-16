"""Fold-isolated, paired gap-filling experiments and immutable final export."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import tempfile
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from . import dataCleaning as dc
from .gapFilling import (methodNames, patternSizes, patternMask, missingPatternCodes,
    reconstructNdviTrajectory, createClimatologyAccumulator, updateClimatology,
    estimateNdviClimatology, climatologyForMethod, createReconstructionBoundsAccumulator,
    updateReconstructionBounds, finalizeReconstructionBounds, validateReconstructionBounds)


def loadCleaningConfiguration(reportDirectory, assignmentSha256, mode):
    manifest = json.loads((Path(reportDirectory)/'cleaningConfiguration.json').read_text(encoding='utf-8'))
    if manifest['assignmentSha256'] != assignmentSha256 or manifest.get('protocolVersion') != 3 or manifest.get('decoderTreatment') != 'sameFrozenRangeAndIqrAllPartitions':
        raise ValueError('Expected the final 2.2 run03 manifest and frozen assignment.')
    if manifest['configuration']['cropDomainMode'] != mode:
        raise ValueError('Crop-domain mode mismatch.')
    return manifest['configuration'], manifest


def loadReadableInventory(partitions, reportDirectory):
    from .dataSplitting import assignmentDigest
    manifest = json.loads((Path(reportDirectory)/'initialAvailabilityConfiguration.json').read_text(encoding='utf-8'))
    if manifest['assignmentSha256'] != assignmentDigest(partitions):
        raise ValueError('Initial availability manifest does not match frozen partitions.')
    summary = pd.read_csv(Path(reportDirectory)/'fieldAvailability.csv',dtype={'fieldId':str})
    inventory = partitions.merge(summary[['fieldId','status']],on='fieldId',how='left',validate='one_to_one')
    if inventory.status.isna().any() or len(inventory)!=len(summary):
        raise ValueError('Initial availability inventory does not match frozen partitions.')
    inventory['sowingMonth'] = pd.to_datetime(inventory.sowingDate).dt.month
    return inventory


def buildLeaveOneYearOutFolds(inventory):
    training = inventory.loc[inventory.partition.eq('train')]
    if training.growingSeason.isna().any():
        raise ValueError('Missing training growing season.')
    seasons = sorted(training.growingSeason.unique())
    train = training.loc[training.status.eq('readable')].copy()
    if len(seasons) < 2 or set(train.growingSeason) != set(seasons):
        raise ValueError('Every training season must contain readable fields; at least two seasons are required.')
    return [(year,train.loc[train.growingSeason.ne(year)].copy(),train.loc[train.growingSeason.eq(year)].copy()) for year in seasons]


def cleanedEncoder(row, weeklyNdviDirectory, fitted):
    observed = dc.readObservedField(row.fieldId,weeklyNdviDirectory)
    cleaned, eligibility = dc.cleanObservedField(observed,row.partition,fitted)
    ids, values = dc.observedMatrix(cleaned.rename(columns={'ndviObserved':'ndviOriginal','ndviCleaned':'ndviObserved'}))
    keep = eligibility.set_index('pixelId').loc[ids,'isForecastEligible'].to_numpy()
    return ids[keep], values[keep,:9]


def fitFoldReconstruction(trainingFields, weeklyNdviDirectory, cleaningConfiguration, experimentConfiguration, showProgress=True):
    if not trainingFields.partition.eq('train').all():
        raise ValueError('Training-only parameter estimation.')
    fitted = dc.fitCleaningParameters(trainingFields,weeklyNdviDirectory,cleaningConfiguration,showProgress)
    accumulator = createClimatologyAccumulator()
    boundsAccumulator = createReconstructionBoundsAccumulator()
    patternCounts = np.zeros(512,dtype=np.int64)
    for row in tqdm(trainingFields.itertuples(index=False),total=len(trainingFields),disable=not showProgress,desc='Fit encoder climatology and missing patterns'):
        _, values = cleanedEncoder(row,weeklyNdviDirectory,fitted)
        if len(values):
            updateClimatology(accumulator,values,row.sowingMonth)
            updateReconstructionBounds(boundsAccumulator,values)
            patternCounts += np.bincount(missingPatternCodes(values),minlength=512)
    if not patternCounts.sum():
        raise ValueError('No fitting encoder trajectories.')
    climatology = estimateNdviClimatology(accumulator,experimentConfiguration['minimumMonthlyValues'],experimentConfiguration['minimumMonthlyFields'])
    _attachReconstructionBounds(climatology,boundsAccumulator,cleaningConfiguration,experimentConfiguration)
    return fitted, climatology, patternCounts


def _attachReconstructionBounds(climatology, accumulator, cleaningConfiguration, experimentConfiguration):
    mode=experimentConfiguration.get('reconstructionBounds','physical')
    if mode not in ('physical','empiricalBinMinMax'):
        raise ValueError(f'Unknown reconstruction bounds mode: {mode}')
    if mode=='empiricalBinMinMax':
        limits,records=finalizeReconstructionBounds(accumulator,cleaningConfiguration['minimumNdvi'],cleaningConfiguration['maximumNdvi'])
        climatology['reconstructionBounds']=limits
        climatology['reconstructionBoundRecords']=records


def fitBoundsFromFrozenFold(evaluation, year, fitting, weeklyNdviDirectory, cleaningConfiguration, experimentConfiguration, showProgress=True):
    """Reuse frozen IQR, monthly/pooled climatology and masking frequencies; scan fitting fields only for extrema."""
    if not fitting.partition.eq('train').all() or fitting.growingSeason.eq(year).any():
        raise ValueError('Held-out or nontraining field in bounds estimation.')
    fitted,climatology,counts=_replayFoldParameters(evaluation,year,fitting,cleaningConfiguration)
    accumulator=createReconstructionBoundsAccumulator()
    checkClimatology=createClimatologyAccumulator()
    checkCounts=np.zeros(512,dtype=np.int64)
    for row in tqdm(fitting.itertuples(index=False),total=len(fitting),disable=not showProgress,desc=f'Fit empirical limits, excluding {year}'):
        _,values=cleanedEncoder(row,weeklyNdviDirectory,fitted)
        if len(values):
            updateReconstructionBounds(accumulator,values)
            updateClimatology(checkClimatology,values,row.sowingMonth)
            checkCounts+=np.bincount(missingPatternCodes(values),minlength=512)
    if not np.array_equal(counts,checkCounts):
        raise ValueError(f'Fitting pattern frequencies changed for {year}.')
    check=estimateNdviClimatology(checkClimatology,experimentConfiguration['minimumMonthlyValues'],experimentConfiguration['minimumMonthlyFields'])
    if not np.allclose(check['pooled'],climatology['pooled'],rtol=1e-10,atol=1e-12) or any(not np.allclose(check['monthly'][m],climatology['monthly'][m],rtol=1e-10,atol=1e-12) for m in range(1,13)):
        raise ValueError(f'Fitting climatologies changed for {year}.')
    original=evaluation['climatologies'].loc[evaluation['climatologies'].growingSeason.eq(year)].drop(columns='growingSeason')
    for col in ('numberOfValues','numberOfFields','usesPooledFallback'):
        a=original.sort_values(['sowingMonth','weeklyBin'])[col].to_numpy()
        b=pd.DataFrame(check['records']).sort_values(['sowingMonth','weeklyBin'])[col].to_numpy()
        if not np.array_equal(a,b): raise ValueError(f'Fitting climatology support changed for {year}.')
    climatology['records']=original.to_dict('records')
    fitted['fitSeasons']=sorted(map(int,fitting.growingSeason.unique()))
    fitted['fitFieldIds']=sorted(fitting.fieldId.astype(str))
    _attachReconstructionBounds(climatology,accumulator,cleaningConfiguration,experimentConfiguration)
    return fitted,climatology,counts


def stableRng(seed, *keys):
    digest = hashlib.sha256(json.dumps([int(seed),*map(str,keys)]).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8],'little'))


def generateArtificialMissingMasks(values, patternCounts, rng, repetitions=3):
    """Draw final patterns from the fitting distribution conditional on compatibility.

    The final missing mask must include all natural gaps, hide at least one known
    value, and leave >=2 observations. No artificial reference is invented.
    Returns arrays of source row indices, final pattern codes, and number of
    trajectories with no compatible positive-frequency pattern.
    """
    natural = missingPatternCodes(values)
    if repetitions < 1:
        raise ValueError('At least one masking repetition is required.')
    positive = np.flatnonzero((patternCounts>0) & (patternSizes>=1) & (patternSizes<=7))
    rowParts, codeParts = [], []
    unsupported = 0
    for code in np.unique(natural):
        rows = np.flatnonzero(natural==code)
        compatible = positive[((positive & code)==code) & (positive!=code)]
        if not len(compatible):
            unsupported += len(rows)
            continue
        rows = np.repeat(rows,repetitions)
        weights = patternCounts[compatible].astype(float)
        rowParts.append(rows)
        codeParts.append(rng.choice(compatible,size=len(rows),p=weights/weights.sum()))
    return (np.concatenate(rowParts) if rowParts else np.empty(0,dtype=int),
            np.concatenate(codeParts) if codeParts else np.empty(0,dtype=int),unsupported)


def gapPosition(code, k):
    known = np.flatnonzero(~patternMask(code))
    return 'leading' if k < known[0] else ('trailing' if k > known[-1] else 'internal')


# Lookup is independent of observations or fitted parameters.
gapPositionLookup = np.array([gapPosition(code,k) if patternSizes[code] <= 7 else 'unsupported' for code in range(512) for k in range(9)])

def evaluateField(values, month, climatology, patternCounts, rng, repetitions, minimumNdvi=.05, maximumNdvi=1.):
    """One field. Sufficient statistics per method/pattern/bin, not individual pixels."""
    rows, codes, unsupported = generateArtificialMissingMasks(values,patternCounts,rng,repetitions)
    if not len(rows):
        return pd.DataFrame(),0,unsupported
    original = values[rows]
    mask = (codes[:,None] & (2 ** np.arange(9))) != 0
    masked = np.where(mask,np.nan,original)
    hidden = np.isfinite(original) & ~np.isfinite(masked)
    if not hidden.any(axis=1).all() or (np.isfinite(masked).sum(axis=1)<2).any():
        raise AssertionError('Invalid artificial mask.')
    complete = np.isfinite(original).all(axis=1)
    records=[]
    # Encode pattern × bin, then reduce all targets in one vectorized pass.
    groups = codes[:,None]*9+np.arange(9)[None,:]
    for method in methodNames:
        prediction=reconstructNdviTrajectory(masked,method,climatologyForMethod(method,climatology,month),minimumNdvi,maximumNdvi,climatology.get('reconstructionBounds'))
        for population,subset in [('primary',np.ones(len(original),dtype=bool)),('complete',complete)]:
            take=hidden & subset[:,None]
            keys=groups[take]; target=original[take].astype(float)
            error=prediction[take]-target
            count=np.bincount(keys,minlength=512*9)
            active=np.flatnonzero(count)
            if not len(active): continue
            code=active//9; k=active%9
            lower,upper=validateReconstructionBounds(climatology.get('reconstructionBounds'),minimumNdvi,maximumNdvi)
            atLower=np.isclose(prediction[take],lower[keys%9],atol=1e-7,rtol=0)
            atUpper=np.isclose(prediction[take],upper[keys%9],atol=1e-7,rtol=0)
            records.append(pd.DataFrame(dict(method=method,population=population,missingPatternCode=code,weeklyBin=k,
                gapPosition=gapPositionLookup[active],numberOfTargets=count[active],
                numberAtLowerBound=np.bincount(keys,weights=atLower.astype(int),minlength=512*9)[active].astype(np.int64),
                numberAtUpperBound=np.bincount(keys,weights=atUpper.astype(int),minlength=512*9)[active].astype(np.int64),
                sumSquaredError=np.bincount(keys,weights=error**2,minlength=512*9)[active],
                sumAbsoluteError=np.bincount(keys,weights=np.abs(error),minlength=512*9)[active],
                sumError=np.bincount(keys,weights=error,minlength=512*9)[active],
                sumReference=np.bincount(keys,weights=target,minlength=512*9)[active])))
    return pd.concat(records,ignore_index=True),len(rows),unsupported


def evaluateGapFillingMethods(inventory, weeklyNdviDirectory, cleaningConfiguration, experimentConfiguration, showProgress=True, baselineEvaluation=None):
    """Run one fold per training season from original observations; validation and test never read."""
    tables, supports, distributions, climatologies, fenceTables, fitRecords = [],[],[],[],[],[]
    boundTables=[]
    cfg = experimentConfiguration
    for year, fitting, held in buildLeaveOneYearOutFolds(inventory):
        if baselineEvaluation is None:
            fitted, climatology, counts = fitFoldReconstruction(fitting,weeklyNdviDirectory,cleaningConfiguration,cfg,showProgress)
        else:
            fitted, climatology, counts = fitBoundsFromFrozenFold(baselineEvaluation,year,fitting,weeklyNdviDirectory,cleaningConfiguration,cfg,showProgress)
        if 'reconstructionBoundRecords' in climatology:
            boundTables.append(pd.DataFrame(climatology['reconstructionBoundRecords']).assign(growingSeason=year))
        fitRecords.append(dict(growingSeason=year,fitSeasons=','.join(map(str,fitted['fitSeasons'])),numberOfFitFields=len(fitting),selectedF3=fitted['selectedEarlyThreshold']))
        fenceTables.append(fitted['referenceThresholds'].assign(growingSeason=year))
        climatologies.append(pd.DataFrame(climatology['records']).assign(growingSeason=year))
        distributions.append(pd.DataFrame(dict(growingSeason=year,missingPatternCode=np.arange(512),numberOfMissingBins=patternSizes,numberOfPixels=counts)))
        for row in tqdm(held.itertuples(index=False),total=len(held),disable=not showProgress,desc=f'Evaluate {year}'):
            _, values = cleanedEncoder(row,weeklyNdviDirectory,fitted)
            observedCounts = np.isfinite(values).sum(axis=1)
            candidates = values[observedCounts>=cfg['minimumEvaluationObservedBins']]
            rng = stableRng(cfg['randomSeed'],year,row.fieldId)
            cap = cfg['maximumEvaluationPixelsPerField']
            if cap is not None and len(candidates)>cap:
                candidates = candidates[np.sort(rng.choice(len(candidates),size=cap,replace=False))]
            table, draws, unsupported = evaluateField(candidates,row.sowingMonth,climatology,counts,rng,cfg['maskRepetitions'],cleaningConfiguration['minimumNdvi'],cleaningConfiguration['maximumNdvi'])
            supports.append(dict(growingSeason=year,fieldId=row.fieldId,sowingMonth=row.sowingMonth,numberEligible=len(values),numberAtLeastSeven=int((observedCounts>=7).sum()),numberAtLeastEight=int((observedCounts>=8).sum()),numberComplete=int((observedCounts==9).sum()),numberCandidates=len(candidates),numberMaskDraws=draws,numberUnsupported=unsupported))
            if not table.empty:
                table = table.assign(growingSeason=year,fieldId=row.fieldId)
                for name in ('method','population','gapPosition'):
                    table[name] = table[name].astype('category')
                tables.append(table)
    if baselineEvaluation is not None:
        actual=pd.DataFrame(supports).assign(fieldId=lambda x:x.fieldId.astype(str)).sort_values(['growingSeason','fieldId']).reset_index(drop=True)
        expected=baselineEvaluation['support'].assign(fieldId=lambda x:x.fieldId.astype(str)).sort_values(['growingSeason','fieldId']).reset_index(drop=True)
        pd.testing.assert_frame_equal(actual,expected[actual.columns],check_dtype=False)
    if not tables: raise ValueError('No artificial targets available in any fold.')
    return {'errors':pd.concat(tables,ignore_index=True),'support':pd.DataFrame(supports),'patterns':pd.concat(distributions,ignore_index=True),'climatologies':pd.concat(climatologies,ignore_index=True),'fences':pd.concat(fenceTables,ignore_index=True),'folds':pd.DataFrame(fitRecords), 'reconstructionBounds':pd.concat(boundTables,ignore_index=True) if boundTables else pd.DataFrame()}


errorColumns = ['numberOfTargets','sumSquaredError','sumAbsoluteError','sumError','sumReference']


def calculateGapFillingMetrics(errors, patterns, minimumPatternTargets=20, minimumPatternFields=2):
    """Pattern-standardized value-level errors on common supported patterns.

    The weight of a pattern is its fitting frequency multiplied by its number
    of missing bins. Frequencies are fold-specific (not fit to the held-out year).
    Support is determined without using error magnitudes. No average of RMSEs.
    """
    data = errors.loc[errors.population.eq('primary')]
    # Pattern frequencies are exported for every scheduled fold, including folds
    # without scored targets. Never infer the expected seasons from errors alone.
    seasons = set(patterns.growingSeason.unique())
    if len(seasons) < 2 or patterns.growingSeason.isna().any() or set(data.growingSeason) != seasons:
        raise ValueError('Every scheduled fold must have primary scored targets.')
    if not data.method.isin(methodNames).all():
        raise ValueError('Unknown gap-filling method.')
    grouped = data.groupby(['growingSeason','method','missingPatternCode'],as_index=False,observed=True)[errorColumns].sum()
    paired = grouped.groupby(['growingSeason','missingPatternCode'],observed=True).agg(methods=('method','nunique'),minimumTargets=('numberOfTargets','min'),maximumTargets=('numberOfTargets','max'),minimumReference=('sumReference','min'),maximumReference=('sumReference','max'))
    if not (paired.methods.eq(len(methodNames)) & paired.minimumTargets.eq(paired.maximumTargets) & np.isclose(paired.minimumReference,paired.maximumReference)).all():
        raise AssertionError('The methods must share the same scored observations.')
    coverage = data.loc[data.method.eq('M1')].groupby(['growingSeason','missingPatternCode']).agg(numberOfTargets=('numberOfTargets','sum'),numberOfFields=('fieldId','nunique')).reset_index()
    patternSupport = patterns.merge(coverage,on=['growingSeason','missingPatternCode'],how='left',validate='one_to_one').fillna({'numberOfTargets':0,'numberOfFields':0})
    patternSupport['eligibleWeight'] = np.where(patternSupport.numberOfMissingBins.between(1,7),patternSupport.numberOfPixels*patternSupport.numberOfMissingBins,0)
    patternSupport['supported'] = (patternSupport.eligibleWeight>0)&(patternSupport.numberOfTargets>=minimumPatternTargets)&(patternSupport.numberOfFields>=minimumPatternFields)
    common = patternSupport.groupby('missingPatternCode').supported.sum()
    common = common.index[common.eq(len(seasons))]
    if len(common)==0:
        raise ValueError('No common supported missing-data patterns across all scheduled folds. Review support, not method errors.')
    patternSupport['commonSupport'] = patternSupport.missingPatternCode.isin(common)
    patternSupport['weight'] = patternSupport.eligibleWeight.where(patternSupport.commonSupport,0)
    denominator = patternSupport.groupby('growingSeason').weight.transform('sum')
    patternSupport['weight'] /= denominator
    mass = (patternSupport.eligibleWeight.where(patternSupport.commonSupport,0).groupby(patternSupport.growingSeason).sum() /
            patternSupport.groupby('growingSeason').eligibleWeight.sum())
    weighted = grouped.merge(patternSupport.loc[patternSupport.commonSupport,['growingSeason','missingPatternCode','weight']],on=['growingSeason','missingPatternCode'],how='inner',validate='many_to_one')
    if not weighted.groupby(['growingSeason','method'],observed=True).size().eq(len(common)).all():
        raise AssertionError('Unpaired pattern coverage.')
    records=[]
    for (year,method),g in weighted.groupby(['growingSeason','method'],observed=True):
        w = g.weight.to_numpy(); n=g.numberOfTargets.to_numpy()
        mse = np.sum(w*g.sumSquaredError.to_numpy()/n)
        mean = np.sum(w*g.sumReference.to_numpy()/n)
        rmse = np.sqrt(mse)
        records.append(dict(growingSeason=year,method=method,RMSE=rmse,RRMSE=100*rmse/mean,MAE=np.sum(w*g.sumAbsoluteError.to_numpy()/n),bias=np.sum(w*g.sumError.to_numpy()/n),meanReference=mean,numberOfTargets=int(n.sum()),numberOfPatterns=len(common),supportedWeightFraction=float(mass.loc[year])))
    metrics=pd.DataFrame(records)
    expectedPairs = {(year, method) for year in seasons for method in methodNames}
    if (metrics.empty or set(zip(metrics.growingSeason, metrics.method)) != expectedPairs
            or len(metrics) != len(expectedPairs)
            or not metrics.groupby('growingSeason').meanReference.agg(lambda x:np.allclose(x,x.iloc[0])).all()):
        raise AssertionError('Expected one paired annual metric per scheduled season and method with common denominators.')
    return metrics,patternSupport


def calculateDescriptiveMetrics(errors, groupColumns):
    """Unweighted pooled errors for secondary diagnostics, never used in selection."""
    g=errors.groupby(groupColumns,as_index=False,observed=True)[errorColumns].sum()
    g['RMSE']=np.sqrt(g.sumSquaredError/g.numberOfTargets)
    g['MAE']=g.sumAbsoluteError/g.numberOfTargets
    g['bias']=g.sumError/g.numberOfTargets
    g['RRMSE']=100*g.RMSE/(g.sumReference/g.numberOfTargets)
    return g


def exportReconstructedInputs(inventory, weeklyNdviDirectory, fitted, climatology, selectedMethod, destination, assignmentSha256, experimentConfiguration, showProgress=True):
    """Atomic new export. No decoder imputation or source modification."""
    from .dataSplitting import assignmentDigest
    if assignmentDigest(inventory)!=assignmentSha256:
        raise ValueError('Frozen assignment mismatch.')
    if sorted(inventory.loc[inventory.partition.eq('train') & inventory.status.eq('readable'),'fieldId'].astype(str)) != fitted['fitFieldIds']:
        raise ValueError('Final fit must contain all readable training fields and no others.')
    if experimentConfiguration.get('reconstructionBounds')=='empiricalBinMinMax' and 'reconstructionBounds' not in climatology:
        raise ValueError('Final empirical reconstruction bounds are missing.')
    destination=Path(destination)
    if destination.exists(): raise FileExistsError(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix='.gapFilling-',dir=destination.parent))
    try:
        for name in ('encoderNdvi','referenceNdvi','trajectoryEligibility'): (staging/name).mkdir()
        reports=[]
        cfg=fitted['configuration']
        for row in tqdm(inventory.itertuples(index=False),total=len(inventory),disable=not showProgress,desc='Export reconstructed encoder inputs'):
            if row.status!='readable':
                reports.append(dict(fieldId=row.fieldId,partition=row.partition,growingSeason=row.growingSeason,status=row.status,numberEligible=0))
                continue
            observed=dc.readObservedField(row.fieldId,weeklyNdviDirectory)
            cleaned, eligibility=dc.cleanObservedField(observed,row.partition,fitted)
            ids=eligibility.loc[eligibility.isForecastEligible,'pixelId']
            encoder=cleaned.loc[cleaned.pixelId.isin(ids)&cleaned.weeklyBin.lt(9)].sort_values(['pixelId','weeklyBin']).copy()
            matrix=encoder.ndviCleaned.to_numpy().reshape(-1,9)
            reconstructed=reconstructNdviTrajectory(matrix,selectedMethod,climatologyForMethod(selectedMethod,climatology,row.sowingMonth),cfg['minimumNdvi'],cfg['maximumNdvi'],climatology.get('reconstructionBounds'))
            encoder['isReconstructed']=encoder.ndviCleaned.isna()
            encoder['ndviInput']=reconstructed.ravel().astype(np.float32)
            reference=cleaned.loc[cleaned.pixelId.isin(ids)&cleaned.weeklyBin.ge(9)].copy()
            encoder.to_parquet(staging/'encoderNdvi'/f'{row.fieldId}_encoderNdvi.parquet',index=False,compression='zstd')
            reference.to_parquet(staging/'referenceNdvi'/f'{row.fieldId}_referenceNdvi.parquet',index=False,compression='zstd')
            eligibility.to_parquet(staging/'trajectoryEligibility'/f'{row.fieldId}_eligibility.parquet',index=False,compression='zstd')
            reports.append(dict(fieldId=row.fieldId,partition=row.partition,growingSeason=row.growingSeason,status=row.status,numberEligible=len(ids),numberSupervised=int(eligibility.isSupervisedEligible.sum()),numberReconstructed=int(encoder.isReconstructed.sum())))
        pd.DataFrame(reports).to_csv(staging/'reconstructionSummary.csv',index=False)
        pd.DataFrame(climatology['records']).to_csv(staging/'ndviClimatologies.csv',index=False)
        fitted['referenceThresholds'].to_csv(staging/'referenceIqrThresholds.csv',index=False)
        if 'reconstructionBoundRecords' in climatology:
            pd.DataFrame(climatology['reconstructionBoundRecords']).to_csv(staging/'encoderReconstructionBounds.csv',index=False)
        manifest=dict(protocolVersion=1,assignmentSha256=assignmentSha256,selectedMethod=selectedMethod,cleaningConfiguration=cfg,experimentConfiguration=experimentConfiguration,selectedEarlyThreshold=fitted['selectedEarlyThreshold'],fitFieldIds=fitted['fitFieldIds'],fitSeasons=fitted['fitSeasons'],encoderBins=list(range(9)),decoderBins=list(range(9,21)),decoderReconstructed=False)
        (staging/'gapFillingConfiguration.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        os.rename(staging,destination)
        return pd.DataFrame(reports)
    finally:
        if staging.exists(): shutil.rmtree(staging)


def loadDiagnosticReplayReports(reportDirectory, assignmentSha256, cleaningConfiguration, experimentConfiguration):
    """Recover full-precision reports from section 17 without refitting LOYO."""
    root = Path(reportDirectory)
    manifest = json.loads((root/'gapFillingExperiment.json').read_text(encoding='utf-8'))
    if (manifest.get('protocolVersion') != 1 or manifest['assignmentSha256'] != assignmentSha256
            or manifest['cleaningConfiguration'] != cleaningConfiguration
            or manifest['experimentConfiguration'] != experimentConfiguration):
        raise ValueError('Saved LOYO reports do not match the current experiment configuration.')
    names = dict(folds='foldFitSummary', support='foldSupportByField', patterns='foldMissingPatternFrequencies',
                 climatologies='foldClimatologies', fences='foldIqrThresholds',
                 patternSupport='commonMissingPatternSupport', annualMetrics='annualWeightedMetrics',
                 weeklyMetrics='weeklyBinMetrics')
    if experimentConfiguration.get('reconstructionBounds')=='empiricalBinMinMax': names['reconstructionBounds']='foldReconstructionBounds'
    return {key:pd.read_csv(root/f'{name}.csv', dtype={'fieldId':str}, float_precision='round_trip')
            for key,name in names.items()}


def _replayFoldParameters(evaluation, year, fitting, cleaningConfiguration):
    record = evaluation['folds'].loc[evaluation['folds'].growingSeason.eq(year)]
    if len(record)!=1: raise ValueError(f'Expected one fold record for {year}.')
    record = record.iloc[0]
    if set(map(int,str(record.fitSeasons).split(','))) != set(fitting.growingSeason) or int(record.numberOfFitFields)!=len(fitting):
        raise ValueError(f'Fitting population mismatch for {year}.')
    bounds = evaluation['fences'].loc[evaluation['fences'].growingSeason.eq(year)].sort_values('weeklyBin').drop(columns='growingSeason').reset_index(drop=True)
    if bounds.weeklyBin.tolist()!=list(range(21)): raise ValueError('Incomplete IQR fences.')
    selected = None if pd.isna(record.selectedF3) else float(record.selectedF3)
    fitted = dict(configuration=dict(cleaningConfiguration), selectedEarlyThreshold=selected,
                  encoderThresholds=bounds.iloc[:9].copy(),referenceThresholds=bounds)
    table = evaluation['climatologies'].loc[evaluation['climatologies'].growingSeason.eq(year)]
    if table.duplicated(['sowingMonth','weeklyBin']).any() or len(table)!=117:
        raise ValueError('Incomplete fold climatologies.')
    curves = {int(month):g.sort_values('weeklyBin').ndviClimatology.to_numpy(dtype=float) for month,g in table.groupby('sowingMonth')}
    if set(curves)!=set(range(13)) or any(len(v)!=9 or not np.isfinite(v).all() for v in curves.values()):
        raise ValueError('Invalid fold climatologies.')
    climatology = dict(pooled=curves[0],monthly={m:curves[m] for m in range(1,13)})
    if 'reconstructionBounds' in evaluation and not evaluation['reconstructionBounds'].empty:
        limits=evaluation['reconstructionBounds'].loc[evaluation['reconstructionBounds'].growingSeason.eq(year)].sort_values('weeklyBin')
        if limits.weeklyBin.tolist()!=list(range(9)): raise ValueError('Incomplete empirical reconstruction bounds.')
        lower,upper=validateReconstructionBounds(limits[['minimum','maximum']].to_numpy().T,cleaningConfiguration['minimumNdvi'],cleaningConfiguration['maximumNdvi'])
        climatology['reconstructionBounds']=np.stack([lower,upper])
    patterns = evaluation['patterns'].loc[evaluation['patterns'].growingSeason.eq(year)].sort_values('missingPatternCode')
    if patterns.missingPatternCode.tolist()!=list(range(512)): raise ValueError('Incomplete missing-pattern frequencies.')
    return fitted,climatology,patterns.numberOfPixels.to_numpy(dtype=np.int64)


def collectPairedReconstructionDiagnostics(inventory, weeklyNdviDirectory, evaluation, patternSupport,
        annualMetrics, cleaningConfiguration, experimentConfiguration, maximumTargetsPerSeason=2000,
        diagnosticSeed=42, showProgress=True):
    """Replay evaluated fields using stored fold parameters; no fitting or selection.

    Scatter: uniform priority sampling of artificially hidden target occurrences
    within each held-out year, restricted to the primary common patterns. The
    same sampled events are reconstructed for all six methods. Examples: one
    originally complete and one partly observed draw, preferring coverage of
    all three scored gap positions, then selecting by independent random rank.
    No error magnitude is used for sampling. Source files must be unchanged.
    """
    if maximumTargetsPerSeason < 1: raise ValueError('Positive graphic sample size required.')
    cfg=experimentConfiguration
    support=evaluation['support'].copy(); support['fieldId']=support.fieldId.astype(str)
    if support.duplicated(['growingSeason','fieldId']).any(): raise ValueError('Duplicate support records.')
    common=patternSupport.loc[patternSupport.commonSupport.eq(True)]
    if common.empty: raise ValueError('No common supported patterns.')
    samples=[]; exampleChoices={}; audits=[]; climatologies={}
    for year,fitting,held in buildLeaveOneYearOutFolds(inventory):
        fitted,climatology,counts=_replayFoldParameters(evaluation,year,fitting,cleaningConfiguration)
        if cfg.get('reconstructionBounds')=='empiricalBinMinMax' and 'reconstructionBounds' not in climatology:
            raise ValueError(f'Empirical reconstruction bounds missing for {year}.')
        climatologies[year]=climatology
        expected=support.loc[support.growingSeason.eq(year)].set_index('fieldId')
        if set(expected.index)!=set(held.fieldId.astype(str)): raise ValueError('Held-out field support mismatch.')
        # Fields with no candidate were not scored in the original experiment.
        held=held.loc[held.fieldId.astype(str).isin(expected.index[expected.numberCandidates.gt(0)])]
        commonYear=common.loc[common.growingSeason.eq(year)].set_index('missingPatternCode').sort_index()
        commonCodes=commonYear.index.to_numpy(dtype=int)
        targetCounts=np.zeros(512,dtype=np.int64); fieldCounts=targetCounts.copy(); referenceSums=np.zeros(512)
        retained=[]
        for row in tqdm(held.itertuples(index=False),total=len(held),disable=not showProgress,desc=f'Replay diagnostics {year}'):
            fieldId=str(row.fieldId)
            ids,values=cleanedEncoder(row,weeklyNdviDirectory,fitted)
            observedCounts=np.isfinite(values).sum(axis=1)
            eligible=np.flatnonzero(observedCounts>=cfg['minimumEvaluationObservedBins'])
            rng=stableRng(cfg['randomSeed'],year,row.fieldId)
            cap=cfg['maximumEvaluationPixelsPerField']
            if cap is not None and len(eligible)>cap:
                eligible=eligible[np.sort(rng.choice(len(eligible),size=cap,replace=False))]
            candidates=values[eligible]; candidateIds=ids[eligible]
            rows,codes,unsupported=generateArtificialMissingMasks(candidates,counts,rng,cfg['maskRepetitions'])
            report=expected.loc[fieldId]
            actual=dict(numberEligible=len(values),numberAtLeastSeven=int((observedCounts>=7).sum()),
                numberAtLeastEight=int((observedCounts>=8).sum()),numberComplete=int((observedCounts==9).sum()),
                numberCandidates=len(candidates),numberMaskDraws=len(rows),numberUnsupported=unsupported)
            if any(int(report[k])!=v for k,v in actual.items()):
                raise ValueError(f'Replay support mismatch for {year}/{fieldId}; check source data and configuration.')
            original=candidates[rows]
            masked=np.where((codes[:,None] & (2**np.arange(9)))!=0,np.nan,original)
            hidden=np.isfinite(original)&~np.isfinite(masked)
            take=hidden & np.isin(codes,commonCodes)[:,None]
            drawIndex,bins=np.nonzero(take)
            if not len(drawIndex): continue
            targetCode=codes[drawIndex]
            fieldTargets=np.bincount(targetCode,minlength=512)
            targetCounts+=fieldTargets; fieldCounts+=fieldTargets>0
            referenceSums+=np.bincount(targetCode,weights=original[drawIndex,bins].astype(float),minlength=512)
            # Independent graphic RNG: never alters the original evaluation RNG.
            priority=stableRng(diagnosticSeed,'scatter',year,fieldId).random(len(drawIndex))
            top=np.argsort(priority,kind='stable')[:maximumTargetsPerSeason]
            for i in top:
                d=int(drawIndex[i]); k=int(bins[i])
                retained.append((float(priority[i]),year,fieldId,candidateIds[rows[d]],d,k,int(codes[d]),int(row.sowingMonth),float(original[d,k]),masked[d].copy()))
            # Bounded year-level storage; retain the smallest random priorities.
            retained=sorted(retained,key=lambda x:x[0])[:maximumTargetsPerSeason]
            # Prefer examples with all three scored positions, independently of error.
            pos=gapPositionLookup[codes[:,None]*9+np.arange(9)[None,:]]
            numberPositions=sum((take & (pos==p)).any(axis=1).astype(int) for p in ('leading','internal','trailing'))
            complete=np.isfinite(original).all(axis=1)
            ranks=stableRng(diagnosticSeed,'example',year,fieldId).random(len(rows))
            for label,subset in [('complete',complete),('partial',~complete)]:
                options=np.flatnonzero(subset & (numberPositions>0))
                if not len(options): continue
                best=options[np.lexsort((ranks[options],-numberPositions[options]))[0]]
                key=(-int(numberPositions[best]),float(ranks[best]))
                if label not in exampleChoices or key<exampleChoices[label][0]:
                    exampleChoices[label]=(key,year,fieldId,candidateIds[rows[best]],int(best),int(codes[best]),int(row.sowingMonth),original[best].copy(),masked[best].copy())
        if not np.array_equal(targetCounts[commonCodes],commonYear.numberOfTargets.to_numpy(dtype=int)) or not np.array_equal(fieldCounts[commonCodes],commonYear.numberOfFields.to_numpy(dtype=int)):
            raise ValueError(f'Common-pattern target/field support mismatch in {year}.')
        meanReference=np.sum(commonYear.weight.to_numpy()*referenceSums[commonCodes]/targetCounts[commonCodes])
        annual=annualMetrics.loc[annualMetrics.growingSeason.eq(year)]
        if len(annual)!=6 or not np.allclose(annual.meanReference,meanReference,rtol=1e-10,atol=1e-12) or not annual.numberOfTargets.eq(targetCounts.sum()).all():
            raise ValueError(f'Annual reference summary mismatch in {year}.')
        audits.append(dict(growingSeason=year,numberOfReplayedFields=len(held),numberOfCommonTargets=int(targetCounts.sum()),numberOfDisplayedTargets=len(retained),weightedMeanReference=meanReference))
        samples.extend(retained)
    scatter=[]
    for _,year,fieldId,pixelId,drawIndex,k,code,month,target,masked in samples:
        scatter.append(dict(growingSeason=year,fieldId=fieldId,pixelId=pixelId,drawIndex=drawIndex,weeklyBin=k,missingPatternCode=code,sowingMonth=month,observedNdvi=target))
    scatter=pd.DataFrame(scatter)
    if scatter.empty: raise ValueError('No diagnostic scatter targets.')
    matrices=np.stack([s[-1] for s in samples]); bins=scatter.weeklyBin.to_numpy()
    for (year,month),index in scatter.groupby(['growingSeason','sowingMonth']).groups.items():
        index=np.asarray(index,dtype=int)
        for method in methodNames:
            pred=reconstructNdviTrajectory(matrices[index],method,climatologyForMethod(method,climatologies[year],month),cleaningConfiguration['minimumNdvi'],cleaningConfiguration['maximumNdvi'],climatologies[year].get('reconstructionBounds'))
            scatter.loc[index,method]=pred[np.arange(len(index)),bins[index]]
    examples=[]
    for label,(_,year,fieldId,pixelId,drawIndex,code,month,original,masked) in exampleChoices.items():
        data=pd.DataFrame(dict(example=label,growingSeason=year,fieldId=fieldId,pixelId=pixelId,drawIndex=drawIndex,sowingMonth=month,missingPatternCode=code,weeklyBin=np.arange(9),originalObservedNdvi=original,retainedNdvi=masked,
            observationStatus=np.where(np.isfinite(masked),'retained',np.where(np.isfinite(original),'artificiallyMasked','preExistingMissing'))))
        for method in methodNames:
            data[method]=reconstructNdviTrajectory(masked[None,:],method,climatologyForMethod(method,climatologies[year],month),cleaningConfiguration['minimumNdvi'],cleaningConfiguration['maximumNdvi'],climatologies[year].get('reconstructionBounds'))[0]
        examples.append(data)
    if not examples: raise ValueError('No supported trajectory examples.')
    return scatter,pd.concat(examples,ignore_index=True),pd.DataFrame(audits)
