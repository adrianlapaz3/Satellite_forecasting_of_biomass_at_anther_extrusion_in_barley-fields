"""Direct multi-horizon LightGBM benchmark using frozen development and Test data."""
from pathlib import Path
import gc
import json
import tempfile
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from .prepareData import CompactDataset, DIMENSIONS, sha256File
from .hyperparameterOptimization import canonicalDigest, writeJson, validateDevelopmentRows
from .experimentEvaluation import auditTestDataset, summarizeForecasts
from .referenceModels import TRAIN_SEASONS, VALIDATION_SEASONS, readCompletedReference

EXPERIMENTS = tuple(DIMENSIONS)
CANDIDATES = ({'num_leaves':31}, {'num_leaves':63}, {'num_leaves':127})
STATIC = ('utmEasting','utmNorthing','sowingDayOfYear')
WEATHER = ('meanTemperature','precipitation','solarRadiation','photoperiodHours','cumulativePrecipitation','cumulativeGrowingDegreeDays','photothermalQuotient')


def featureNames(experiment):
    if experiment not in EXPERIMENTS: raise ValueError('Unknown experiment.')
    return [f'ndvi_b{i}' for i in range(9)] + (list(STATIC) if experiment in ('E2','E4') else []) + ([f'{name}_b{i}' for i in range(9) for name in WEATHER] if experiment in ('E3','E4') else [])


def loadIndices(compactDirectory, samplingDirectory):
    compact, sampling = Path(compactDirectory), Path(samplingDirectory)
    cfg = json.loads((compact/'datasetConfiguration.json').read_text())
    sc = json.loads((sampling/'samplingConfiguration.json').read_text())
    if sc['compactConfigurationSha256'] != sha256File(compact/'datasetConfiguration.json') or cfg['encoderBins'] != list(range(9)) or cfg['decoderBins'] != list(range(9,21)) or cfg['testReconstruction'] is not False:
        raise ValueError('Incompatible frozen dataset or sampling.')
    indices = {}
    for partition in ('train','validation'):
        for subset in ('full','optimization'):
            name=f'{partition}_{subset}Rows.npy'; path=sampling/name
            if sha256File(path)!=sc['indexSha256'][name]: raise ValueError(f'Changed index: {name}')
            indices[partition,subset]=np.load(path,allow_pickle=False)
    return indices, sc


def freezeDevelopment(compactDirectory, samplingDirectory, outputDirectory, settings, software):
    compact, sampling, root = map(Path,(compactDirectory,samplingDirectory,outputDirectory))
    _, sc=loadIndices(compact,sampling)
    cfg=json.loads((compact/'datasetConfiguration.json').read_text())
    protocol=dict(protocolVersion=1, experiments=list(EXPERIMENTS), settings=settings, software=software,
        featureNames={e:featureNames(e) for e in EXPERIMENTS}, decoderBins=cfg['decoderBins'],
        trainSeasons=list(TRAIN_SEASONS), validationSeasons=list(VALIDATION_SEASONS), trainEncoder='jointDevelopment', trainTargets='targetReconstructed', validationEncoder='M3', validationReferences='primary',
        selectionMetric='pooled observed Validation RRMSE', compactConfigurationSha256=sha256File(compact/'datasetConfiguration.json'),
        samplingConfigurationSha256=sha256File(sampling/'samplingConfiguration.json'), indexSha256=sc['indexSha256'],
        developmentFileSha256={p:{n:sha256File(compact/p/n) for n in ['fieldMetadata.csv',*cfg['arrayFiles'][p]]} for p in ('train','validation')},
        sourceCodeSha256={n:sha256File(Path(__file__).with_name(n)) for n in ('lightgbmBenchmark.py','prepareData.py','targetReconstruction.py','experimentEvaluation.py','metrics.py','hyperparameterOptimization.py','referenceModels.py')})
    root.mkdir(parents=True,exist_ok=True)
    ensureProtocol(root/'lightgbmTrainingProtocol.json',protocol,root/'trained')
    return protocol


def ensureProtocol(path, protocol, existing):
    if path.exists():
        if canonicalDigest(json.loads(path.read_text()))!=canonicalDigest(protocol): raise ValueError(f'Protocol changed: {path}; preserve prior outputs.')
    else:
        if existing.exists(): raise ValueError('Outputs exist without protocol.')
        writeJson(path,protocol)


def buildMatrix(data, rows, experiment, batchSize=65536):
    """Flatten nine NDVI bins, static descriptors once, and time-major weather."""
    rows=validateDevelopmentRows(data,rows)
    view='jointDevelopment' if data.partition=='train' else 'causalM3'
    x=np.empty((len(rows),DIMENSIONS[experiment][1]),np.float32)
    for lo in range(0,len(rows),batchSize):
        x[lo:lo+batchSize]=data.batch(rows[lo:lo+batchSize],experiment,'flat',encoderView=view)['X']
    if not np.isfinite(x).all(): raise ValueError('Nonfinite input.')
    a=data.arrays
    if data.partition=='train':
        y=a['targetReconstructed'][rows]
        if not np.isfinite(y).all(): raise ValueError('Incomplete reconstructed Train labels.')
        return x,y,None
    y=a['targetObserved'][rows]; mask=a['targetObservedMask'][rows]
    if not np.array_equal(mask,np.isfinite(y)): raise ValueError('Invalid Validation masks.')
    return x,y,mask


def verifyFullRows(data, indices):
    if set(data.fields.growingSeason)!=set(TRAIN_SEASONS if data.partition == "train" else VALIDATION_SEASONS) or not data.fields.partition.eq(data.partition).all(): raise ValueError('Unexpected development population.')
    full=validateDevelopmentRows(data,indices[data.partition,'full'])
    if not np.array_equal(full,np.flatnonzero(data.arrays['isSupervisedEligible'])): raise ValueError('Full supervised index mismatch.')
    validateDevelopmentRows(data,indices[data.partition,'optimization'])


def fitHorizonModels(train, validation, experiment, candidate, settings, modelDirectory=None):
    """One independent regressor per horizon; early stopping on observed M3 Validation."""
    x,y,_=train; vx,vy,mask=validation
    params={**settings['baseParameters'],**candidate}
    if modelDirectory is not None: Path(modelDirectory).mkdir(parents=True,exist_ok=True)
    rows=[]
    # Reuse the Train feature binning for every horizon; only labels change.
    trainSet=lgb.Dataset(x,label=y[:,0],feature_name=featureNames(experiment),free_raw_data=False,params=params)
    for j in range(12):
        valid=mask[:,j]; n=int(valid.sum())
        if n==0: raise ValueError(f'No observed Validation references in bin {j+9}.')
        trainSet.set_label(y[:,j])
        validX=vx[valid]; validY=vy[valid,j]
        validSet=lgb.Dataset(validX,label=validY,reference=trainSet,free_raw_data=True)
        booster=lgb.train(params,trainSet,num_boost_round=settings['maximumRounds'],valid_sets=[validSet],valid_names=['validation'],callbacks=[lgb.early_stopping(settings['earlyStoppingRounds'],first_metric_only=True,verbose=False),lgb.log_evaluation(0)])
        best=int(booster.best_iteration or booster.current_iteration())
        pred=booster.predict(validX,num_iteration=best,num_threads=params['num_threads'])
        if not np.isfinite(pred).all(): raise FloatingPointError('Nonfinite Validation predictions.')
        diff=pred-validY.astype(np.float64)
        rows.append(dict(weeklyBin=j+9,bestIteration=best,count=n,observedSum=float(validY.sum(dtype=np.float64)),squaredError=float(np.dot(diff,diff))))
        if modelDirectory is not None: booster.save_model(str(Path(modelDirectory)/f'bin_{j+9:02d}.txt'),num_iteration=best)
        del booster,validSet,validX,validY,pred,diff
    table=pd.DataFrame(rows)
    count=int(table['count'].sum()); mean=float(table.observedSum.sum()/count)
    if mean<=0: raise ValueError('Undefined pooled Validation RRMSE.')
    return table, float(100*np.sqrt(table.squaredError.sum()/count)/mean)


def readTrained(directory, protocol, experiment):
    directory=Path(directory); result=json.loads((directory/'result.json').read_text())
    if result['status']!='complete' or result['experiment']!=experiment or result['trainingProtocolSha256']!=canonicalDigest(protocol): raise ValueError('Incompatible trained model.')
    expected={'selection.csv','validationHorizon.csv','selectedConfiguration.json',*[f'bin_{i:02d}.txt' for i in range(9,21)]}
    if set(result['artifactSha256'])!=expected: raise ValueError('Missing training artifacts.')
    for n,h in result['artifactSha256'].items():
        if sha256File(directory/n)!=h: raise ValueError(f'Changed model artifact: {n}')
    return result


def trainExperiment(trainData, validationData, indices, experiment, outputDirectory, protocol):
    root=Path(outputDirectory)/'trained'; root.mkdir(parents=True,exist_ok=True); final=root/experiment
    if final.exists(): return readTrained(final,protocol,experiment)
    if any(root.glob(f'.{experiment}_*')): raise RuntimeError('Inspect and move incomplete training directory before restarting.')
    if trainData.partition!='train' or validationData.partition!='validation': raise ValueError('Only Train and Validation are permitted.')
    for data in (trainData,validationData): verifyFullRows(data,indices)
    work=Path(tempfile.mkdtemp(prefix=f'.{experiment}_',dir=root)); start=time.perf_counter(); settings=protocol['settings']
    t=buildMatrix(trainData,indices['train','optimization'],experiment); v=buildMatrix(validationData,indices['validation','optimization'],experiment)
    scores=[]
    for i,candidate in enumerate(settings['candidates']):
        _,score=fitHorizonModels(t,v,experiment,candidate,settings)
        scores.append({'candidate':i,**candidate,'RRMSE':score}); print(experiment,'candidate',i,'Validation RRMSE',score,flush=True)
    del t,v; gc.collect()
    selection=pd.DataFrame(scores); selectedIndex=int(selection.RRMSE.idxmin()); candidate=settings['candidates'][selectedIndex]
    selection.to_csv(work/'selection.csv',index=False)
    t=buildMatrix(trainData,indices['train','full'],experiment); v=buildMatrix(validationData,indices['validation','full'],experiment)
    table,score=fitHorizonModels(t,v,experiment,candidate,settings,work)
    del t,v; gc.collect()
    table.to_csv(work/'validationHorizon.csv',index=False)
    writeJson(work/'selectedConfiguration.json',dict(experiment=experiment,parameters={**settings['baseParameters'],**candidate},candidate=selectedIndex,featureNames=featureNames(experiment),bestIterations=table.bestIteration.tolist(),validationRRMSE=score))
    result=dict(status='complete',experiment=experiment,trainingProtocolSha256=canonicalDigest(protocol),validationRRMSE=score,elapsedSeconds=time.perf_counter()-start,artifactSha256={p.name:sha256File(p) for p in sorted(work.iterdir())})
    writeJson(work/'result.json',result)
    if final.exists(): raise FileExistsError(final)
    work.rename(final); return result


def bindTestProtocol(data, outputDirectory, protocol):
    root=Path(outputDirectory)
    results={e:readTrained(root/'trained'/e,protocol,e) for e in EXPERIMENTS}
    auditTestDataset(data); compact=Path(data.directory)
    if sha256File(compact/'datasetConfiguration.json')!=protocol['compactConfigurationSha256']: raise ValueError('Changed compact dataset.')
    testProtocol=dict(trainingProtocolSha256=canonicalDigest(protocol),modelResultSha256={e:canonicalDigest(r) for e,r in results.items()},compactConfigurationSha256=protocol['compactConfigurationSha256'],testFileSha256={n:sha256File(compact/'test'/n) for n in ['fieldMetadata.csv',*data.configuration['arrayFiles']['test']]},forecastRows=data.size,decoderBins=protocol['decoderBins'],rowOrder='compact Test row order',predictionClipping=False)
    ensureProtocol(root/'lightgbmEvaluationProtocol.json',testProtocol,root/'evaluated')
    return testProtocol


def loadBoosters(directory, experiment):
    """Load the twelve frozen models, also reusable for biomass point inputs."""
    directory=Path(directory); models=[lgb.Booster(model_file=str(directory/f'bin_{i:02d}.txt')) for i in range(9,21)]
    if any(m.feature_name()!=featureNames(experiment) for m in models): raise ValueError('Unexpected model features.')
    return models


def forecastLightGBM(flatInputs, boosters, numThreads=8):
    x=np.asarray(flatInputs,np.float32)
    if x.ndim!=2 or len(boosters)!=12 or not np.isfinite(x).all() or any(m.num_feature()!=x.shape[1] for m in boosters): raise ValueError('Invalid flat input or model count.')
    p=np.column_stack([m.predict(x,num_threads=numThreads) for m in boosters]).astype(np.float32)
    if not np.isfinite(p).all(): raise FloatingPointError('Invalid forecast.')
    return p


def evaluateExperiment(data, outputDirectory, protocol, testProtocol, experiment):
    root=Path(outputDirectory); modelName=f'LightGBM_{experiment}'; evaluation=root/'evaluated'; evaluation.mkdir(exist_ok=True); final=evaluation/modelName
    result=readTrained(root/'trained'/experiment,protocol,experiment)
    if data.partition!='test' or testProtocol['trainingProtocolSha256']!=canonicalDigest(protocol) or testProtocol['modelResultSha256'][experiment]!=canonicalDigest(result): raise ValueError('Incompatible Test protocol.')
    if final.exists(): return readCompletedReference(final,modelName,testProtocol)
    if any(evaluation.glob(f'.{modelName}_*')): raise RuntimeError('Inspect and move incomplete evaluation directory before restarting.')
    work=Path(tempfile.mkdtemp(prefix=f'.{modelName}_',dir=evaluation)); start=time.perf_counter()
    models=loadBoosters(root/'trained'/experiment,experiment); settings=protocol['settings']; batchSize=settings['inferenceBatchSize']
    out=np.lib.format.open_memmap(work/'predictions.npy',mode='w+',dtype=np.float32,shape=(data.size,12)); below=above=0
    from tqdm.auto import tqdm
    for lo in tqdm(range(0,data.size,batchSize),desc=modelName):
        hi=min(data.size,lo+batchSize); x=data.batch(np.arange(lo,hi),experiment,'flat',encoderView='causalM3')['X']
        p=forecastLightGBM(x,models,settings['baseParameters']['num_threads']); out[lo:hi]=p; below+=int((p<0).sum()); above+=int((p>1).sum())
    out.flush(); del out
    summarizeForecasts(data,work/'predictions.npy',work,savePixelMetrics=True)
    result=dict(status='complete',model=modelName,role='main',evaluationProtocolSha256=canonicalDigest(testProtocol),forecastRows=data.size,forecastPositions=data.size*12,belowZero=below,aboveOne=above,elapsedSeconds=time.perf_counter()-start,artifactSha256={p.name:sha256File(p) for p in sorted(work.iterdir())})
    writeJson(work/'result.json',result)
    if final.exists(): raise FileExistsError(final)
    work.rename(final); return result
