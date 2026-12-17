"""Final development-only Seq2Seq training with fixed hyperparameters and seed replicates."""
from pathlib import Path
import gc
import hashlib
import json
import math
import tempfile
import time

import numpy as np

from .hyperparameterOptimization import (
    canonicalDigest, writeJson, validateDevelopmentRows, buildTeacherForcedDataset,
    buildForecastValidationFactory, buildTrainingCallbacks, SELECTION_METRIC,
)


def sha256File(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def loadSelectedConfiguration(studyDirectory, experiment, compactDirectory, samplingDirectory, sourceDirectory):
    """Reject stale or inconsistent Optuna handoffs before loading training arrays."""
    studyDirectory = Path(studyDirectory)
    selectedPath = studyDirectory / 'bestHyperparameters.json'
    selected = json.loads(selectedPath.read_text())
    protocol = json.loads((studyDirectory / 'studyProtocol.json').read_text())
    if selected['status'] != 'optimizedOnDevelopment' or selected['experiment'] != experiment or protocol['experiment'] != experiment:
        raise ValueError('Expected optimized configuration for this experiment.')
    if canonicalDigest(protocol) != selected['studyProtocolSha256']:
        raise ValueError('Study protocol fingerprint mismatch.')
    if selected['dataProvenance'] != protocol['dataProvenance'] or selected['software'] != protocol['software']:
        raise ValueError('Selected configuration provenance mismatch.')
    if selected['trainingConfiguration'] != protocol['trainingConfiguration']:
        raise ValueError('Training policy differs from the study.')
    params = selected['bestHyperparameters']
    if set(params) != set(protocol['searchSpace']):
        raise ValueError('Selected search parameters are incomplete.')
    if selected['modelConfiguration'] != {**protocol['baseModelConfiguration'], **params}:
        raise ValueError('Effective model configuration does not match selected parameters.')
    for name in ('schedulerConfiguration', 'earlyStoppingConfiguration'):
        if {k: v for k, v in selected[name].items() if k != 'minimumLearningRate'} != protocol[name]:
            raise ValueError(f'Changed {name}.')
    if selected['selectionMetric'] != SELECTION_METRIC or selected['trainingConfiguration']['selectionMetric'] != SELECTION_METRIC:
        raise ValueError('Unexpected selection metric.')
    if not math.isfinite(selected['bestValidationRrmse']) or selected['completedTrials'] < 1:
        raise ValueError('No finite completed optimization result.')
    provenance = selected['dataProvenance']
    compactPath = Path(compactDirectory) / 'datasetConfiguration.json'
    samplingPath = Path(samplingDirectory) / 'samplingConfiguration.json'
    compact = json.loads(compactPath.read_text())
    sampling = json.loads(samplingPath.read_text())
    if sha256File(compactPath) != provenance['compactConfigurationSha256'] or sha256File(samplingPath) != provenance['samplingConfigurationSha256']:
        raise ValueError('Dataset or sampling configuration changed since optimization.')
    if compact['assignmentSha256'] != provenance['assignmentSha256'] or sampling['indexSha256'] != provenance['indexSha256']:
        raise ValueError('Partition or sampling fingerprint mismatch.')
    if sampling['compactConfigurationSha256'] != provenance['compactConfigurationSha256']:
        raise ValueError('Sampling indices do not belong to this dataset.')
    if compact['testReconstruction'] is not False or compact['cropDomainMode'] != 'retrospective':
        raise ValueError('Unexpected dataset protocol.')
    for name, digest in provenance['sourceCodeSha256'].items():
        if sha256File(Path(sourceDirectory) / name) != digest:
            raise ValueError(f'Source code changed since optimization: {name}')
    model = selected['modelConfiguration']
    if (model['encoderSteps'] != len(compact['encoderBins']) or model['decoderSteps'] != len(compact['decoderBins']) or
            model['encoderFeatures'] != len(compact['experimentFeatures'][experiment]) or model['decoderFeatures'] != 1 or
            protocol['encoderPredictorNames'] != compact['experimentFeatures'][experiment] or
            protocol['encoderBins'] != compact['encoderBins'] or protocol['decoderBins'] != compact['decoderBins']):
        raise ValueError('Model dimensions or feature order mismatch.')
    return selected, sha256File(selectedPath)


def loadFullRows(dataset, samplingDirectory, selected):
    """Load the frozen full supervised indices, not the optimization subset."""
    name = f'{dataset.partition}_fullRows.npy'
    path = Path(samplingDirectory) / name
    if sha256File(path) != selected['dataProvenance']['indexSha256'][name]:
        raise ValueError(f'Index fingerprint mismatch: {name}')
    rows = validateDevelopmentRows(dataset, np.load(path, allow_pickle=False))
    if len(rows) != np.count_nonzero(dataset.arrays['isSupervisedEligible']):
        raise ValueError('Full index does not contain all supervised rows.')
    return rows


def prepareTrainingProtocol(outputDirectory, selected, selectedSha256, primarySeed, replicateSeeds, software):
    """Bind one experiment output directory to immutable settings and seed roles."""
    seeds = [primarySeed, *replicateSeeds]
    if len(set(seeds)) != len(seeds) or any(not isinstance(s, int) or s < 0 for s in seeds):
        raise ValueError('Seeds must be distinct nonnegative integers.')
    outputDirectory = Path(outputDirectory)
    outputDirectory.mkdir(parents=True, exist_ok=True)
    protocol = {'protocolVersion': 1, 'experiment': selected['experiment'],
                'selectedConfigurationSha256': selectedSha256, 'studyProtocolSha256': selected['studyProtocolSha256'],
                'primarySeed': primarySeed, 'replicateSeeds': list(replicateSeeds),
                'modelConfiguration': selected['modelConfiguration'],
                'trainingConfiguration': selected['trainingConfiguration'],
                'schedulerConfiguration': selected['schedulerConfiguration'],
                'earlyStoppingConfiguration': selected['earlyStoppingConfiguration'],
                'dataProvenance': selected['dataProvenance'], 'trainingSample': 'full',
                'validationSample': 'full', 'software': software,
                'trainingSourceSha256': sha256File(__file__)}
    path = outputDirectory / 'trainingProtocol.json'
    if path.exists():
        if canonicalDigest(json.loads(path.read_text())) != canonicalDigest(protocol):
            raise ValueError('Training protocol changed; preserve the previous results before proceeding.')
    else:
        if any(outputDirectory.glob('seed_*')):
            raise ValueError('Existing seed directories without a training protocol.')
        writeJson(path, protocol)
    return protocol


def readCompletedSeed(directory, protocol, seed):
    """Verify saved result and model artifacts before reusing a completed seed."""
    directory = Path(directory)
    result = json.loads((directory / 'result.json').read_text())
    if result['status'] != 'complete' or result['seed'] != seed or result['trainingProtocolSha256'] != canonicalDigest(protocol):
        raise ValueError(f'Incompatible completed seed: {seed}')
    expected = {'bestModel.weights.h5', 'encoder.keras', 'decoder.keras', 'history.csv', 'modelConfiguration.json'}
    if set(result['artifactSha256']) != expected:
        raise ValueError(f'Incomplete artifact list for seed {seed}.')
    for name, digest in result['artifactSha256'].items():
        if sha256File(directory / name) != digest:
            raise ValueError(f'Artifact fingerprint mismatch: {name}')
    return result


def _trainSeed(trainData, validationData, trainRows, validationRows, protocol, seed, outputDirectory):
    """Train one fresh model, restoring best Validation weights before saving.

    Completed seeds are reused. Incomplete seeds are not resumed at epoch level.
    A temporary directory is kept on failure for inspection; only a complete
    set of artifacts is published as seed_<number>.
    """
    import tensorflow as tf
    from . import seq2seq

    if trainData.partition != 'train' or validationData.partition != 'validation':
        raise ValueError('Only the frozen Train and Validation partitions are permitted.')
    if seed not in [protocol['primarySeed'], *protocol['replicateSeeds']]:
        raise ValueError('Seed not included in the training protocol.')
    outputDirectory = Path(outputDirectory)
    seedDirectory = outputDirectory / f'seed_{seed}'
    if seedDirectory.exists():
        return readCompletedSeed(seedDirectory, protocol, seed)
    if any(outputDirectory.glob(f'.seed_{seed}_*')):
        raise RuntimeError(f'Incomplete seed {seed} exists. Inspect and move it before restarting.')
    workingDirectory = Path(tempfile.mkdtemp(prefix=f'.seed_{seed}_', dir=outputDirectory))
    modelConfiguration = dict(protocol['modelConfiguration'])
    trainingConfiguration = {**protocol['trainingConfiguration'], 'randomSeed': seed}
    batchSize = trainingConfiguration['batchSize']
    scheduler = protocol['schedulerConfiguration']
    earlyStopping = protocol['earlyStoppingConfiguration']
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    started = time.perf_counter()
    try:
        writeJson(workingDirectory / 'modelConfiguration.json', {'modelConfiguration': modelConfiguration,
                  'trainingConfiguration': trainingConfiguration, 'schedulerConfiguration': scheduler,
                  'earlyStoppingConfiguration': earlyStopping})
        trainDataset = buildTeacherForcedDataset(trainData, trainRows, protocol['experiment'], batchSize, seed, True)
        validationDataset = buildTeacherForcedDataset(validationData, validationRows, protocol['experiment'], batchSize, seed, False)
        forecastFactory = buildForecastValidationFactory(validationData, validationRows, protocol['experiment'], trainingConfiguration['inferenceBatchSize'])
        trainingModel, encoderModel, decoderModel = seq2seq.buildModels(**modelConfiguration)
        callbacks, stopper, minimumLR = buildTrainingCallbacks(encoderModel, decoderModel, modelConfiguration,
            trainingConfiguration, scheduler, earlyStopping, forecastFactory, workingDirectory / 'history.csv')
        if not math.isclose(minimumLR, scheduler['minimumLearningRate'], rel_tol=1e-12) or not math.isclose(minimumLR, earlyStopping['minimumLearningRate'], rel_tol=1e-12):
            raise ValueError('Selected minimum learning rate is inconsistent.')
        history = trainingModel.fit(trainDataset, validation_data=validationDataset,
            epochs=trainingConfiguration['maximumEpochs'], callbacks=callbacks, shuffle=False, verbose=0)
        if stopper.bestEpoch is None or not math.isfinite(stopper.bestValue):
            raise FloatingPointError('No finite best validation epoch.')
        bestIndex = stopper.bestEpoch - 1
        # Verify restored weights on a fresh full, forecast-consistent validation pass.
        restoredLogs = {}
        callbacks[0].on_epoch_end(bestIndex, restoredLogs)
        restoredScore = float(restoredLogs[SELECTION_METRIC])
        if not math.isclose(restoredScore, stopper.bestValue, rel_tol=1e-5, abs_tol=1e-4):
            raise ValueError('Restored model does not reproduce the selected validation score.')
        paths = seq2seq.saveInferenceModels(trainingModel, encoderModel, decoderModel, workingDirectory)
        # Verify saved inference models on the same small M3 batch before publishing.
        x = validationData.batch(validationRows[:64], protocol['experiment'], 'sequential', encoderView='causalM3')['X']
        forecast = seq2seq.buildAutoregressiveForecaster(encoderModel, decoderModel, modelConfiguration['decoderSteps'])
        loadedEncoder = tf.keras.models.load_model(paths['encoder'], compile=False)
        loadedDecoder = tf.keras.models.load_model(paths['decoder'], compile=False)
        loadedForecast = seq2seq.buildAutoregressiveForecaster(loadedEncoder, loadedDecoder, modelConfiguration['decoderSteps'])
        np.testing.assert_allclose(np.asarray(forecast(x)), np.asarray(loadedForecast(x)), rtol=1e-5, atol=1e-6)
        artifactNames = ['bestModel.weights.h5', 'encoder.keras', 'decoder.keras', 'history.csv', 'modelConfiguration.json']
        result = {'status': 'complete', 'experiment': protocol['experiment'], 'seed': seed,
                  'role': 'primary' if seed == protocol['primarySeed'] else 'replicate',
                  'trainingProtocolSha256': canonicalDigest(protocol), 'bestEpoch': int(stopper.bestEpoch),
                  'epochsRun': len(history.epoch), 'modelParameters': int(trainingModel.count_params()),
                  'bestValidationRrmse': float(stopper.bestValue), 'restoredValidationRrmse': restoredScore,
                  'validationReferenceCount': int(restoredLogs['val_autoregressive_count']),
                  'teacherForcedValLossAtBestEpoch': float(history.history['val_loss'][bestIndex]),
                  'trainRows': len(trainRows), 'validationRows': len(validationRows),
                  'elapsedSeconds': time.perf_counter() - started,
                  'artifactSha256': {name: sha256File(workingDirectory / name) for name in artifactNames}}
        writeJson(workingDirectory / 'result.json', result)
        if seedDirectory.exists():
            raise FileExistsError(seedDirectory)
        workingDirectory.rename(seedDirectory)
        return result
    finally:
        tf.keras.backend.clear_session()
        gc.collect()


def trainSeed(trainData, validationData, trainRows, validationRows, protocol, seed, outputDirectory):
    """Serialize identical seed jobs while allowing distinct seeds on separate GPUs."""
    from .parallelExecution import CoordinatorLock
    with CoordinatorLock(Path(outputDirectory) / '.seedLocks' / f'seed_{seed}'):
        return _trainSeed(trainData, validationData, trainRows, validationRows, protocol, seed, outputDirectory)
