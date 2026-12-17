"""Test-only autoregressive forecasting and reproducible evaluation."""
from pathlib import Path
import gc
import json
import shutil
import tempfile
import time

import numpy as np
import pandas as pd
from .metrics import referenceStatistics, metricsFromStatistics, METRIC_NAMES
from .modelTraining import sha256File, readCompletedSeed, loadSelectedConfiguration
from .hyperparameterOptimization import canonicalDigest, writeJson


def loadEvaluationInputs(trainingDirectory, studyDirectory, compactDirectory, samplingDirectory, sourceDirectory, experiment):
    """Verify the frozen development-to-Test handoff without opening development arrays."""
    trainingDirectory = Path(trainingDirectory)
    protocol = json.loads((trainingDirectory/'trainingProtocol.json').read_text())
    selected, digest = loadSelectedConfiguration(studyDirectory, experiment, compactDirectory, samplingDirectory, sourceDirectory)
    if protocol['experiment'] != experiment or protocol['selectedConfigurationSha256'] != digest:
        raise ValueError('Training does not correspond to the selected experiment.')
    for key in ('studyProtocolSha256','modelConfiguration','trainingConfiguration','schedulerConfiguration','earlyStoppingConfiguration','dataProvenance'):
        if protocol[key] != selected[key]:
            raise ValueError(f'Training handoff mismatch: {key}')
    if protocol['trainingSample'] != 'full' or protocol['validationSample'] != 'full':
        raise ValueError('Expected full development training.')
    if protocol['primarySeed'] != 42 or protocol['replicateSeeds'] != [11,22,33,44,55]:
        raise ValueError('Unexpected seed protocol.')
    seeds = [protocol['primarySeed'],*protocol['replicateSeeds']]
    results = {seed:readCompletedSeed(trainingDirectory/f'seed_{seed}',protocol,seed) for seed in seeds}
    return protocol, results


def auditTestDataset(data):
    """Validate row alignment and both reference masks without changing eligibility."""
    if data.partition != 'test' or data.configuration['testReconstruction'] is not False:
        raise ValueError('Expected Test with M3 only.')
    if any(name in data.arrays for name in ('ndviEncoderJoint','targetReconstructed')):
        raise ValueError('Development reconstruction must not enter Test.')
    a = data.arrays
    if set(data.fields.growingSeason) != {2024,2025} or not data.fields.partition.eq('test').all():
        raise ValueError('Unexpected Test seasons or partition.')
    offset=0
    for i, field in enumerate(data.fields.itertuples(index=False)):
        lo, hi = int(field.startRow), int(field.endRow)
        if field.fieldIndex != i or lo != offset or hi-lo != field.numberForecastPixels or hi<=lo or not np.all(a['fieldIndex'][lo:hi]==i):
            raise ValueError('Invalid field-to-row alignment.')
        if len(np.unique(a['pixelId'][lo:hi])) != hi-lo:
            raise ValueError('Duplicate pixel identity within field.')
        x=a['ndviEncoder'][lo:hi]
        y,u=a['targetObserved'][lo:hi],a['targetUnfiltered'][lo:hi]
        m,q=a['targetObservedMask'][lo:hi],a['targetUnfilteredMask'][lo:hi]
        if not np.isfinite(x).all() or not np.array_equal(m,np.isfinite(y)) or not np.array_equal(q,np.isfinite(u)) or (m&~q).any() or not np.array_equal(y[m],u[m]):
            raise ValueError('Inconsistent Test references or encoder.')
        if not np.array_equal(m.any(axis=1),a['isSupervisedEligible'][lo:hi]) or m.any(axis=1).sum()!=field.numberSupervisedPixels:
            raise ValueError('Test reference support mismatch.')
        offset=hi
    if offset!=data.size or data.fields.fieldId.duplicated().any():
        raise ValueError('Invalid Test field inventory.')


def prepareEvaluationProtocol(outputDirectory, data, trainingProtocol, results, software, inferenceBatchSize):
    """Bind predictions to exact Test files, models and evaluation code."""
    root=Path(outputDirectory); root.mkdir(parents=True,exist_ok=True)
    folder=Path(data.directory)/'test'
    filenames=['fieldMetadata.csv',*data.configuration['arrayFiles']['test']]
    protocol=dict(protocolVersion=1, experiment=trainingProtocol['experiment'],
                  trainingProtocolSha256=canonicalDigest(trainingProtocol),
                  compactConfigurationSha256=sha256File(Path(data.directory)/'datasetConfiguration.json'),
                  testFileSha256={n:sha256File(folder/n) for n in filenames},
                  modelResultSha256={str(k):canonicalDigest(v) for k,v in results.items()},
                  primarySeed=trainingProtocol['primarySeed'],replicateSeeds=trainingProtocol['replicateSeeds'],
                  encoderView='M3',decoderBins=data.configuration['decoderBins'],referenceSets=['primary','complementary'],
                  inferenceBatchSize=int(inferenceBatchSize),predictionClipping=False,software=software,
                  sourceCodeSha256={n:sha256File(Path(__file__).with_name(n)) for n in ('metrics.py','experimentEvaluation.py','prepareData.py','seq2seq.py')})
    path=root/'evaluationProtocol.json'
    if path.exists():
        if canonicalDigest(json.loads(path.read_text()))!=canonicalDigest(protocol):
            raise ValueError('Evaluation protocol changed; preserve prior results before proceeding.')
    else:
        if any(root.glob('seed_*')): raise ValueError('Seed outputs exist without an evaluation protocol.')
        writeJson(path,protocol)
    return protocol


def writeForecasts(data, experiment, forecaster, destination, batchSize):
    """Forecast all rows in frozen order, including rows without observed targets."""
    if data.partition!='test' or batchSize<1: raise ValueError('Expected Test and positive batch size.')
    out=np.lib.format.open_memmap(destination,mode='w+',dtype=np.float32,shape=(data.size,12))
    from tqdm.auto import tqdm
    for lo in tqdm(range(0,data.size,batchSize),desc=f'{experiment} Test inference'):
        hi=min(lo+batchSize,data.size)
        x=data.batch(np.arange(lo,hi),experiment,'sequential',encoderView='causalM3')['X']
        p=np.asarray(forecaster(x))
        if p.shape!=(hi-lo,12) or not np.isfinite(p).all(): raise FloatingPointError('Invalid forecast batch.')
        out[lo:hi]=p
    out.flush(); del out


def summarizeForecasts(data, predictionPath, destination, savePixelMetrics=False):
    """Export pooled, seasonal, weekly and field metrics for both reference masks.

    Pixel metrics use primary references only and are saved for the primary model.
    Their implicit row index is identical to the frozen compact Test row index.
    """
    destination=Path(destination)
    p=np.load(predictionPath,mmap_mode='r',allow_pickle=False)
    if p.shape!=(data.size,12) or p.dtype!=np.float32: raise ValueError('Invalid prediction array.')
    a=data.arrays; seasons=sorted(data.fields.growingSeason.unique())
    aggregate=[]; horizon=[]; fields=[]; fieldHorizon=[]
    pixel=None
    if savePixelMetrics:
        pixel=np.lib.format.open_memmap(destination/'pixelMetrics.npy',mode='w+',dtype=np.float32,shape=(data.size,len(METRIC_NAMES)))
    for referenceSet,valueName,maskName in [('primary','targetObserved','targetObservedMask'),('complementary','targetUnfiltered','targetUnfilteredMask')]:
        bySeason={s:np.zeros((12,10),np.float64) for s in seasons}
        for f in data.fields.itertuples(index=False):
            lo,hi=int(f.startRow),int(f.endRow)
            y,m,pr=a[valueName][lo:hi],a[maskName][lo:hi],p[lo:hi]
            stats=referenceStatistics(y,pr,m,axis=0)
            bySeason[f.growingSeason]+=stats
            meta=dict(referenceSet=referenceSet,growingSeason=int(f.growingSeason),fieldId=str(f.fieldId),fieldIndex=int(f.fieldIndex))
            fields.append({**meta,'forecastPixels':hi-lo,**metricsFromStatistics(stats.sum(axis=0))})
            fm=metricsFromStatistics(stats)
            for j in range(12):
                fieldHorizon.append({**meta,'weeklyBin':j+9,**{k:v[j] for k,v in fm.items()}})
            if pixel is not None and referenceSet=='primary':
                pm=metricsFromStatistics(referenceStatistics(y,pr,m,axis=1))
                pixel[lo:hi]=np.column_stack([pm[k] for k in METRIC_NAMES])
        for season,stats in [('all',sum(bySeason.values())),*bySeason.items()]:
            meta=dict(referenceSet=referenceSet,growingSeason=str(season))
            aggregate.append({**meta,**metricsFromStatistics(stats.sum(axis=0))})
            hm=metricsFromStatistics(stats)
            for j in range(12):
                horizon.append({**meta,'weeklyBin':j+9,'startDas':7*(j+9),'endDas':7*(j+9)+6,**{k:v[j] for k,v in hm.items()}})
        if int(sum(v[:,0].sum() for v in bySeason.values()))!=int(a[maskName].sum()):
            raise ValueError('Reference counts do not reconcile.')
    if pixel is not None:
        pixel.flush(); del pixel
        writeJson(destination/'pixelMetricsColumns.json',{'columns':list(METRIC_NAMES),'rowOrder':'compact Test row order','referenceSet':'primary'})
    for name,records in [('aggregateMetrics',aggregate),('horizonMetrics',horizon),('fieldMetrics',fields),('fieldHorizonMetrics',fieldHorizon)]:
        pd.DataFrame(records).to_csv(destination/f'{name}.csv',index=False)
    return pd.DataFrame(aggregate)


def readCompletedEvaluation(directory, protocol, seed):
    directory=Path(directory); result=json.loads((directory/'result.json').read_text())
    if result['status']!='complete' or result['seed']!=seed or result['evaluationProtocolSha256']!=canonicalDigest(protocol):
        raise ValueError('Incompatible evaluation result.')
    expected={'predictions.npy','aggregateMetrics.csv','horizonMetrics.csv','fieldMetrics.csv','fieldHorizonMetrics.csv'}
    if seed==protocol['primarySeed']: expected|={'pixelMetrics.npy','pixelMetricsColumns.json'}
    if set(result['artifactSha256'])!=expected: raise ValueError('Incomplete evaluation artifacts.')
    for n,d in result['artifactSha256'].items():
        if sha256File(directory/n)!=d: raise ValueError(f'Artifact fingerprint mismatch: {n}')
    return result


def evaluateSeed(data, trainingDirectory, outputDirectory, trainingProtocol, protocol, seed):
    """Load saved inference graphs; publish complete predictions and metrics atomically."""
    import tensorflow as tf
    from .seq2seq import buildAutoregressiveForecaster
    if seed not in [protocol['primarySeed'],*protocol['replicateSeeds']]: raise ValueError('Unknown seed.')
    root=Path(outputDirectory); final=root/f'seed_{seed}'
    modelDir=Path(trainingDirectory)/f'seed_{seed}'
    modelResult=readCompletedSeed(modelDir,trainingProtocol,seed)
    if canonicalDigest(modelResult)!=protocol['modelResultSha256'][str(seed)]: raise ValueError('Model result changed.')
    if final.exists(): return readCompletedEvaluation(final,protocol,seed)
    if any(root.glob(f'.seed_{seed}_*')): raise RuntimeError('Inspect and move incomplete evaluation before restarting.')
    work=Path(tempfile.mkdtemp(prefix=f'.seed_{seed}_',dir=root)); started=time.perf_counter()
    tf.keras.backend.clear_session()
    try:
        encoder=tf.keras.models.load_model(modelDir/'encoder.keras',compile=False)
        decoder=tf.keras.models.load_model(modelDir/'decoder.keras',compile=False)
        model=trainingProtocol['modelConfiguration']
        if tuple(encoder.input_shape[1:])!=(9,model['encoderFeatures']): raise ValueError('Wrong encoder shape.')
        forecast=buildAutoregressiveForecaster(encoder,decoder,12)
        writeForecasts(data,protocol['experiment'],forecast,work/'predictions.npy',protocol['inferenceBatchSize'])
        summarizeForecasts(data,work/'predictions.npy',work,seed==protocol['primarySeed'])
        pred=np.load(work/'predictions.npy',mmap_mode='r'); below=above=0
        for lo in range(0,data.size,100000):
            x=pred[lo:lo+100000]; below+=int((x<0).sum()); above+=int((x>1).sum())
        del pred
        result=dict(status='complete',seed=seed,role=modelResult['role'],experiment=protocol['experiment'],
                    evaluationProtocolSha256=canonicalDigest(protocol),forecastRows=data.size,forecastPositions=data.size*12,
                    belowZero=below,aboveOne=above,elapsedSeconds=time.perf_counter()-started,
                    artifactSha256={f.name:sha256File(f) for f in sorted(work.iterdir())})
        writeJson(work/'result.json',result)
        if final.exists(): raise FileExistsError(final)
        work.rename(final)
        return result
    finally:
        tf.keras.backend.clear_session(); gc.collect()
