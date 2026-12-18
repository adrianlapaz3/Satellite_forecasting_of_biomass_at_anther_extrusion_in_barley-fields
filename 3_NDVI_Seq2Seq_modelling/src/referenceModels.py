"""Train-only NDVI climatology and reproducible reference model evaluation."""
from pathlib import Path
import json
import tempfile
import time

import numpy as np
import pandas as pd

from .prepareData import sha256File
from .hyperparameterOptimization import canonicalDigest, writeJson
from .experimentEvaluation import auditTestDataset, writeForecasts, summarizeForecasts

REFERENCE_MODELS = ('Persistence', 'Climatological_mean', 'Anchored_climatology')
TRAIN_SEASONS = (2019, 2020, 2021, 2022, 2023)
VALIDATION_SEASONS = (2026,)


def fitClimatology(compactDirectory, batchSize=65536):
    """Pool screened observed NDVI by bin in supervised Train rows only.

    Use observed encoder bin 8 as the anchoring climatology and primary
    observed decoder bins 9–20 for the forecast. No imputed values enter.
    Read only necessary arrays, memory mapped, without opening Test.
    """
    if batchSize < 1:
        raise ValueError('Expected positive batch size.')
    folder = Path(compactDirectory) / 'train'
    names = ('encoderObserved', 'targetObserved', 'targetObservedMask', 'isSupervisedEligible')
    a = {n: np.load(folder / f'{n}.npy', mmap_mode='r', allow_pickle=False) for n in names}
    fields = pd.read_csv(folder / 'fieldMetadata.csv', dtype={'fieldId': str})
    n = len(a['isSupervisedEligible'])
    if set(fields.growingSeason) != set(TRAIN_SEASONS) or not fields.partition.eq('train').all():
        raise ValueError('Unexpected Train seasons or partition.')
    if (a['encoderObserved'].shape != (n, 9) or a['targetObserved'].shape != (n, 12)
        or a['targetObservedMask'].shape != (n, 12) or a['isSupervisedEligible'].shape != (n,)
        or a['targetObservedMask'].dtype != np.bool_ or a['isSupervisedEligible'].dtype != np.bool_):
        raise ValueError('Invalid Train array layout.')
    counts = np.zeros(13, dtype=np.int64)
    sums = np.zeros(13, dtype=np.float64)
    for lo in range(0, n, batchSize):
        sl = slice(lo, min(lo + batchSize, n))
        e, y, mask, eligible = (a[k][sl] for k in names)
        if not np.array_equal(mask, np.isfinite(y)) or not np.array_equal(eligible, mask.any(axis=1)):
            raise ValueError('Invalid Train reference mask or eligibility.')
        values = np.column_stack((e[:, 8], y))
        valid = np.column_stack((np.isfinite(e[:, 8]), mask)) & eligible[:, None]
        counts += valid.sum(axis=0)
        sums += np.where(valid, values, 0).sum(axis=0, dtype=np.float64)
    if (counts == 0).any():
        raise ValueError('Climatology lacks observed support for one or more bins.')
    if n != int(fields.numberForecastPixels.sum()) or int(a['isSupervisedEligible'].sum()) != int(fields.numberSupervisedPixels.sum()):
        raise ValueError('Train population does not reconcile with metadata.')
    return pd.DataFrame({'weeklyBin': np.arange(8,21), 'count': counts, 'meanNdvi': sums/counts})


def forecastReference(modelName, encoder, climatology):
    """Return all twelve forecasts, without reference masks or clipping."""
    x = np.asarray(encoder)
    if x.ndim == 3 and x.shape[2] == 1:
        x = x[:, :, 0]
    if x.ndim != 2 or x.shape[1] != 9 or not np.isfinite(x).all():
        raise ValueError('Expected complete nine-bin M3 encoder.')
    if modelName not in REFERENCE_MODELS:
        raise ValueError('Unknown reference model.')
    c = np.asarray(climatology, dtype=np.float64)
    if c.shape != (13,) or not np.isfinite(c).all():
        raise ValueError('Expected finite climatology for bins 8–20.')
    last = x[:, -1:]
    if modelName == 'Persistence':
        p = np.repeat(last, 12, axis=1)
    elif modelName == 'Climatological_mean':
        p = np.broadcast_to(c[None, 1:], (len(x), 12))
    else:
        p = last + (c[None, 1:] - c[0])
    return np.asarray(p, dtype=np.float32)


def freezeReferenceProtocol(compactDirectory, outputDirectory, climatology, software, batchSize=16384):
    """Freeze Train-derived parameters and code before opening Test arrays."""
    root = Path(outputDirectory); root.mkdir(parents=True, exist_ok=True)
    compact = Path(compactDirectory)
    config = json.loads((compact/'datasetConfiguration.json').read_text())
    if config['encoderBins'] != list(range(9)) or config['decoderBins'] != list(range(9,21)) or config['testReconstruction'] is not False:
        raise ValueError('Unexpected frozen horizons or Test reconstruction.')
    protocol = dict(protocolVersion=1, models=list(REFERENCE_MODELS),
        mainModels=list(REFERENCE_MODELS[:2]), supplementaryModels=[REFERENCE_MODELS[2]],
        trainSeasons=list(TRAIN_SEASONS), trainPopulation='supervised Train rows',
        climatologyWeighting='equal valid pixel positions within bin',
        climatologyReferences='observed encoder bin 8 and primary observed decoder bins 9–20',
        climatology=climatology.to_dict(orient='records'),
        anchor='M3 bin 8 minus observed Train bin 8 mean', predictionClipping=False,
        compactConfigurationSha256=sha256File(compact/'datasetConfiguration.json'),
        trainFileSha256={n:sha256File(compact/'train'/n) for n in ('encoderObserved.npy','targetObserved.npy','targetObservedMask.npy','isSupervisedEligible.npy','fieldMetadata.csv')},
        sourceCodeSha256={n:sha256File(Path(__file__).with_name(n)) for n in ('referenceModels.py','prepareData.py','experimentEvaluation.py','metrics.py')},
        decoderBins=config['decoderBins'], encoderView='M3', referenceSets=['primary','complementary'],
        inferenceBatchSize=int(batchSize), software=software)
    path=root/'referenceProtocol.json'
    if path.exists():
        if canonicalDigest(json.loads(path.read_text())) != canonicalDigest(protocol):
            raise ValueError('Reference protocol changed. Preserve previous outputs before restarting.')
    else:
        if any((root/n).exists() for n in REFERENCE_MODELS):
            raise ValueError('Reference outputs exist without a protocol.')
        writeJson(path,protocol)
    climatology.to_csv(root/'trainClimatology.csv',index=False)
    return protocol


def bindTestProtocol(data, outputDirectory, protocol):
    """Use the same Test file fingerprint convention as Seq2Seq evaluation."""
    auditTestDataset(data)
    if sha256File(Path(data.directory)/'datasetConfiguration.json') != protocol['compactConfigurationSha256']:
        raise ValueError('Compact configuration changed.')
    folder=Path(data.directory)/'test'
    testProtocol=dict(referenceProtocolSha256=canonicalDigest(protocol),
        testFileSha256={n:sha256File(folder/n) for n in ['fieldMetadata.csv',*data.configuration['arrayFiles']['test']]},
        forecastRows=data.size,decoderBins=protocol['decoderBins'],rowOrder='compact Test row order')
    path=Path(outputDirectory)/'referenceEvaluationProtocol.json'
    if path.exists():
        if canonicalDigest(json.loads(path.read_text()))!=canonicalDigest(testProtocol):
            raise ValueError('Test evaluation protocol changed.')
    else:
        if any((Path(outputDirectory)/n).exists() for n in REFERENCE_MODELS):
            raise ValueError('Reference outputs exist without Test protocol.')
        writeJson(path,testProtocol)
    return testProtocol


def readCompletedReference(directory, modelName, testProtocol):
    directory=Path(directory)
    result=json.loads((directory/'result.json').read_text())
    if result['status']!='complete' or result['model']!=modelName or result['evaluationProtocolSha256']!=canonicalDigest(testProtocol):
        raise ValueError('Incompatible reference model result.')
    expected={'predictions.npy','aggregateMetrics.csv','horizonMetrics.csv','fieldMetrics.csv','fieldHorizonMetrics.csv','pixelMetrics.npy','pixelMetricsColumns.json'}
    if set(result['artifactSha256'])!=expected:
        raise ValueError('Incomplete reference outputs.')
    for name,digest in result['artifactSha256'].items():
        if sha256File(directory/name)!=digest:
            raise ValueError(f'Artifact fingerprint mismatch: {name}')
    return result


def evaluateReference(data, outputDirectory, protocol, testProtocol, modelName):
    """Generate and score full Test arrays using the shared evaluation code."""
    if modelName not in REFERENCE_MODELS or data.partition!='test':
        raise ValueError('Expected known reference model and Test partition.')
    if testProtocol['referenceProtocolSha256']!=canonicalDigest(protocol):
        raise ValueError('Reference protocol mismatch.')
    root=Path(outputDirectory); final=root/modelName
    if final.exists():
        return readCompletedReference(final, modelName, testProtocol)
    if any(root.glob(f'.{modelName}_*')):
        raise RuntimeError('Inspect and move incomplete outputs before restarting.')
    work=Path(tempfile.mkdtemp(prefix=f'.{modelName}_',dir=root)); started=time.perf_counter()
    c=np.array([row['meanNdvi'] for row in protocol['climatology']])
    writeForecasts(data,'E1',lambda x:forecastReference(modelName,x,c),work/'predictions.npy',protocol['inferenceBatchSize'])
    summarizeForecasts(data,work/'predictions.npy',work,savePixelMetrics=True)
    p=np.load(work/'predictions.npy',mmap_mode='r'); below=above=0
    for lo in range(0,data.size,100000):
        chunk=p[lo:lo+100000]; below+=int((chunk<0).sum()); above+=int((chunk>1).sum())
    del p
    result=dict(status='complete',model=modelName,role='main' if modelName in protocol['mainModels'] else 'supplementary',
        evaluationProtocolSha256=canonicalDigest(testProtocol),forecastRows=data.size,forecastPositions=data.size*12,
        belowZero=below,aboveOne=above,elapsedSeconds=time.perf_counter()-started,
        artifactSha256={f.name:sha256File(f) for f in sorted(work.iterdir())})
    writeJson(work/'result.json',result)
    if final.exists():
        raise FileExistsError(final)
    work.rename(final)
    return result
