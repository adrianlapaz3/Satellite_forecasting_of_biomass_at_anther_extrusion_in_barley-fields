"""Population double-logistic NDVI reference with encoder-only adaptation."""
from pathlib import Path
import json
import tempfile
import time

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit

from .prepareData import sha256File
from .hyperparameterOptimization import canonicalDigest, writeJson
from .experimentEvaluation import auditTestDataset, writeForecasts, summarizeForecasts
from .referenceModels import TRAIN_SEASONS, VALIDATION_SEASONS, readCompletedReference

MODEL_NAME = 'Parametric_curve'
PENALTIES = (0.001, 0.01, 0.1)
CANDIDATES = tuple({'mode': mode, 'penalty': penalty}
                   for mode in ('amplitude', 'basalAmplitude') for penalty in PENALTIES)
TRAIN_FILES = ('encoderObserved.npy', 'targetObserved.npy', 'targetObservedMask.npy',
               'isSupervisedEligible.npy', 'fieldMetadata.csv')
VALIDATION_FILES = ('ndviEncoder.npy', 'targetObserved.npy', 'targetObservedMask.npy',
                    'isSupervisedEligible.npy', 'fieldMetadata.csv')


def readDevelopment(directory, partition, encoderName):
    """Open only the required development arrays as memory maps."""
    if partition not in ('train', 'validation'):
        raise ValueError('Development data only.')
    folder = Path(directory)/partition
    names = (encoderName, 'targetObserved', 'targetObservedMask', 'isSupervisedEligible')
    x,y,m,e = (np.load(folder/f'{name}.npy', mmap_mode='r', allow_pickle=False) for name in names)
    fields = pd.read_csv(folder/'fieldMetadata.csv', dtype={'fieldId':str})
    n = len(e)
    if (set(fields.growingSeason) != set(TRAIN_SEASONS if partition == "train" else VALIDATION_SEASONS) or not fields.partition.eq(partition).all()
        or x.shape != (n,9) or y.shape != (n,12) or m.shape != y.shape or e.shape != (n,)
        or m.dtype != np.bool_ or e.dtype != np.bool_
        or n != fields.numberForecastPixels.sum() or e.sum() != fields.numberSupervisedPixels.sum()):
        raise ValueError('Unexpected development layout or population.')
    return x,y,m,e


def developmentBatches(directory, partition, encoderName, batchSize):
    if batchSize < 1:
        raise ValueError('Positive batch size required.')
    x,y,m,e = readDevelopment(directory,partition,encoderName)
    for lo in range(0,len(e),batchSize):
        sl = slice(lo,lo+batchSize)
        if not np.array_equal(m[sl],np.isfinite(y[sl])) or not np.array_equal(e[sl],m[sl].any(axis=1)):
            raise ValueError('Inconsistent development reference masks.')
        yield x[sl][e[sl]], y[sl][e[sl]], m[sl][e[sl]]


def observedTrainProfile(directory, batchSize=65536):
    """Equal observed pixel weights within each bin; no reconstructed values."""
    count = np.zeros(21,np.int64); total = np.zeros(21,np.float64)
    for x,y,m in developmentBatches(directory,'train','encoderObserved',batchSize):
        values = np.column_stack((x,y)); valid = np.column_stack((np.isfinite(x),m))
        count += valid.sum(axis=0)
        total += np.where(valid,values,0).sum(axis=0,dtype=np.float64)
    if (count == 0).any():
        raise ValueError('Train profile lacks observed support.')
    return pd.DataFrame({'weeklyBin':np.arange(21),'count':count,'meanNdvi':total/count})


def growthShape(bins, shape):
    """Product of increasing and decreasing logistic terms, in weekly-bin units."""
    t = np.asarray(bins,np.float64)
    u,d,su,sd = (float(shape[k]) for k in ('riseMidpoint','declineMidpoint','riseScale','declineScale'))
    if not np.isfinite([u,d,su,sd]).all() or d <= u or min(su,sd) <= 0:
        raise ValueError('Invalid growth shape.')
    return expit((t-u)/su)*expit((d-t)/sd)


def fitPopulationCurve(profile):
    """Fit a bounded, population-wide curve to the observed Train means.

    Count weighting is equivalent to minimizing pooled squared error up to a
    within-bin constant. The upper envelope basal+amplitude is at most one.
    """
    t=profile.weeklyBin.to_numpy(); y=profile.meanNdvi.to_numpy(np.float64)
    count=profile['count'].to_numpy(np.float64)
    if not np.array_equal(t,np.arange(21)) or not np.isfinite(y).all() or (count<=0).any():
        raise ValueError('Invalid population profile.')
    w=np.sqrt(count/count.sum())
    lower=[0,0,-5,1,.25,.25]; upper=[1,1,15,30,10,10]
    def unpack(p):
        b,a,u,gap,su,sd=map(float,p)
        return {'basal':b,'amplitude':(1-b)*a,'shape':{'riseMidpoint':u,'declineMidpoint':u+gap,'riseScale':su,'declineScale':sd}}
    def residual(p):
        q=unpack(p)
        return w*(q['basal']+q['amplitude']*growthShape(t,q['shape'])-y)
    starts=[[.10,.85,u,gap,2,2] for u in (2,5,8) for gap in (10,15,20)]
    fits=[least_squares(residual,p,bounds=(lower,upper),max_nfev=2000,ftol=1e-10,xtol=1e-10,gtol=1e-10) for p in starts]
    valid=[r for r in fits if r.success and np.isfinite(r.cost)]
    if not valid: raise RuntimeError('Population curve fitting failed.')
    best=min(valid,key=lambda r:r.cost); result=unpack(best.x)
    result.update(weightedMeanCurveRmse=float(np.sqrt(2*best.cost)), successfulStarts=len(valid), totalStarts=len(starts),
                  optimizerBounds={'lower':lower,'upper':upper}, parameterOrder=['basal','amplitudeFraction','riseMidpoint','midpointGap','riseScale','declineScale'])
    return result


def adaptParameters(encoder, population, candidate):
    """Solve the ridge-regularized bounded least-squares problem in batches.

    Minimize mean squared encoder error plus lambda times squared distance
    from population coefficients. Constraints: b>=0, A>=0, b+A<=1.
    For the two-parameter case, the constrained optimum is the best feasible
    unconstrained solution or optimum on one of the three triangle edges.
    """
    x=np.asarray(encoder,np.float64)
    if x.ndim==3 and x.shape[2]==1: x=x[:,:,0]
    if x.ndim!=2 or x.shape[1]!=9 or not np.isfinite(x).all():
        raise ValueError('Expected complete nine-bin M3 encoder.')
    b0=float(population['basal']); a0=float(population['amplitude']); lam=float(candidate['penalty'])
    if not np.isfinite([b0,a0,lam]).all() or min(b0,a0)<0 or b0+a0>1+1e-12 or lam<=0:
        raise ValueError('Invalid population coefficients or penalty.')
    g=growthShape(np.arange(9),population['shape']); gm=g.mean(); g2=np.mean(g*g)
    xm=x.mean(axis=1); xg=x@g/9
    if candidate['mode']=='amplitude':
        a=np.clip((xg-b0*gm+lam*a0)/(g2+lam),0,1-b0)
        return np.full(len(x),b0),a
    if candidate['mode']!='basalAmplitude': raise ValueError('Unknown adaptation mode.')
    h00=1+lam; h11=g2+lam; h01=gm; r0=xm+lam*b0; r1=xg+lam*a0
    det=h00*h11-h01*h01
    b=(h11*r0-h01*r1)/det; a=(h00*r1-h01*r0)/det
    # Evaluate quadratic objective without the common constant.
    def objective(b,a): return h00*b*b+2*h01*b*a+h11*a*a-2*r0*b-2*r1*a
    feasible=(b>=0)&(a>=0)&(b+a<=1)
    best=np.where(feasible,objective(b,a),np.inf)
    edges=[(np.zeros(len(x)),np.clip(r1/h11,0,1)),(np.clip(r0/h00,0,1),np.zeros(len(x)))]
    edgeB=np.clip((r0-r1+h11-h01)/(h00+h11-2*h01),0,1)
    edges.append((edgeB,1-edgeB))
    for eb,ea in edges:
        v=objective(eb,ea); replace=v<best
        b=np.where(replace,eb,b); a=np.where(replace,ea,a); best=np.where(replace,v,best)
    return b,a


def forecastParametric(encoder, population, candidate):
    """Point or field-pixel forecast from M3 alone, without post-hoc clipping."""
    b,a=adaptParameters(encoder,population,candidate)
    return np.asarray(b[:,None]+a[:,None]*growthShape(np.arange(9,21),population['shape']),np.float32)


def selectAdaptation(directory, population, batchSize=65536):
    """Select mode and shrinkage by full supervised M3 Validation RRMSE."""
    sse=np.zeros(len(CANDIDATES),np.float64); count=0; total=0.; n=0
    for x,y,m in developmentBatches(directory,'validation','ndviEncoder',batchSize):
        if not np.isfinite(x).all(): raise ValueError('Incomplete M3 encoder.')
        n+=len(x); count+=int(m.sum()); total+=y[m].sum(dtype=np.float64)
        for i,c in enumerate(CANDIDATES):
            p=forecastParametric(x,population,c)
            diff=p[m].astype(np.float64)-y[m]
            sse[i]+=np.dot(diff,diff)
    if count==0 or total<=0: raise ValueError('Undefined Validation RRMSE.')
    rmse=np.sqrt(sse/count); rrmse=100*rmse/(total/count)
    table=pd.DataFrame([{**c,'validationPixels':n,'count':count,'RMSE':float(rmse[i]),'RRMSE':float(rrmse[i])} for i,c in enumerate(CANDIDATES)])
    # Stable order makes ties deterministic; no Test access.
    selected=dict(CANDIDATES[int(np.argmin(rrmse))])
    return table,selected


def freezeParametricProtocol(directory, outputDirectory, profile, population, validation, selected, software, batchSize=16384):
    root=Path(outputDirectory); root.mkdir(parents=True,exist_ok=True); compact=Path(directory)
    cfg=json.loads((compact/'datasetConfiguration.json').read_text())
    if cfg['encoderBins']!=list(range(9)) or cfg['decoderBins']!=list(range(9,21)) or cfg['testReconstruction'] is not False:
        raise ValueError('Invalid frozen dataset horizons.')
    protocol=dict(protocolVersion=1,model=MODEL_NAME,role='main',populationCurve=population,
        trainProfile=profile.to_dict(orient='records'),validationCandidates=validation.to_dict(orient='records'),
        selectedAdaptation=selected,selectionMetric='pooled primary observed Validation RRMSE',
        objective='mean encoder squared error plus penalty times squared distance from population coefficients',
        trainSeasons=list(TRAIN_SEASONS),validationSeasons=list(VALIDATION_SEASONS),trainPopulation='supervised Train screened observed values',
        trainFileSha256={name:sha256File(compact/'train'/name) for name in TRAIN_FILES},
        validationFileSha256={name:sha256File(compact/'validation'/name) for name in VALIDATION_FILES},
        compactConfigurationSha256=sha256File(compact/'datasetConfiguration.json'),
        sourceCodeSha256={name:sha256File(Path(__file__).with_name(name)) for name in ('parametricCurve.py','prepareData.py','referenceModels.py','experimentEvaluation.py','metrics.py')},
        decoderBins=cfg['decoderBins'],encoderView='M3',referenceSets=['primary','complementary'],predictionClipping=False,
        inferenceBatchSize=int(batchSize),software=software)
    path=root/'parametricProtocol.json'
    if path.exists():
        if canonicalDigest(json.loads(path.read_text()))!=canonicalDigest(protocol): raise ValueError('Parametric protocol changed; preserve previous outputs.')
    else:
        if (root/MODEL_NAME).exists(): raise ValueError('Outputs exist without protocol.')
        writeJson(path,protocol)
    profile.to_csv(root/'trainProfile.csv',index=False); validation.to_csv(root/'validationCandidates.csv',index=False)
    return protocol


def bindTestProtocol(data, outputDirectory, protocol):
    auditTestDataset(data); compact=Path(data.directory)
    if sha256File(compact/'datasetConfiguration.json')!=protocol['compactConfigurationSha256']:
        raise ValueError('Compact configuration changed.')
    testProtocol=dict(parametricProtocolSha256=canonicalDigest(protocol),testFileSha256={n:sha256File(compact/'test'/n) for n in ['fieldMetadata.csv',*data.configuration['arrayFiles']['test']]},forecastRows=data.size,decoderBins=protocol['decoderBins'],rowOrder='compact Test row order')
    path=Path(outputDirectory)/'parametricEvaluationProtocol.json'
    if path.exists():
        if canonicalDigest(json.loads(path.read_text()))!=canonicalDigest(testProtocol): raise ValueError('Test protocol changed.')
    else:
        if (Path(outputDirectory)/MODEL_NAME).exists(): raise ValueError('Outputs exist without Test protocol.')
        writeJson(path,testProtocol)
    return testProtocol


def evaluateParametric(data, outputDirectory, protocol, testProtocol):
    if data.partition!='test' or testProtocol['parametricProtocolSha256']!=canonicalDigest(protocol): raise ValueError('Incompatible Test protocol.')
    root=Path(outputDirectory); final=root/MODEL_NAME
    if final.exists(): return readCompletedReference(final,MODEL_NAME,testProtocol)
    if any(root.glob(f'.{MODEL_NAME}_*')): raise RuntimeError('Inspect and move incomplete output before restarting.')
    work=Path(tempfile.mkdtemp(prefix=f'.{MODEL_NAME}_',dir=root)); start=time.perf_counter()
    writeForecasts(data,'E1',lambda x:forecastParametric(x,protocol['populationCurve'],protocol['selectedAdaptation']),work/'predictions.npy',protocol['inferenceBatchSize'])
    summarizeForecasts(data,work/'predictions.npy',work,savePixelMetrics=True)
    p=np.load(work/'predictions.npy',mmap_mode='r'); below=above=0
    for lo in range(0,data.size,100000):
        chunk=p[lo:lo+100000]; below+=int((chunk<0).sum()); above+=int((chunk>1).sum())
    del p
    result=dict(status='complete',model=MODEL_NAME,role='main',evaluationProtocolSha256=canonicalDigest(testProtocol),forecastRows=data.size,forecastPositions=data.size*12,belowZero=below,aboveOne=above,elapsedSeconds=time.perf_counter()-start,artifactSha256={f.name:sha256File(f) for f in sorted(work.iterdir())})
    writeJson(work/'result.json',result)
    if final.exists(): raise FileExistsError(final)
    work.rename(final)
    return result
