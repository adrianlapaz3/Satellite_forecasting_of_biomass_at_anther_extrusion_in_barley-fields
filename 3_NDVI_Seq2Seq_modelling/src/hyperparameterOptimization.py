"""Shared development-only Optuna workflow for NDVI Seq2Seq experiments."""
from pathlib import Path
import gc
import hashlib
import json
import math
import os
import tempfile

import numpy as np
import optuna

SELECTION_METRIC = "val_autoregressive_rrmse"


def canonicalDigest(value):
    """Fingerprint JSON-serializable scientific settings."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                    separators=(",", ":")).encode()).hexdigest()


def writeJson(path, value):
    """Atomically publish JSON without leaving a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as stream:
        temporaryPath = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
        except BaseException:
            temporaryPath.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporaryPath, path)
    finally:
        temporaryPath.unlink(missing_ok=True)


def suggestModelConfiguration(trial, baseConfiguration, searchSpace):
    """Return the full effective model configuration, never mutate the base."""
    config = dict(baseConfiguration)
    for name, spec in searchSpace.items():
        if name not in config:
            raise ValueError(f"Unknown model parameter: {name}")
        if spec["type"] == "categorical":
            config[name] = trial.suggest_categorical(name, spec["choices"])
        elif spec["type"] == "float":
            config[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
        else:
            raise ValueError(f"Unsupported search distribution: {spec}")
    return config


def validateDevelopmentRows(dataset, rows):
    """Reject Test, unsupervised rows, duplicates and invalid indices."""
    if dataset.partition not in ("train", "validation"):
        raise ValueError("Only development partitions are permitted.")
    rows = np.asarray(rows)
    if (rows.ndim != 1 or rows.dtype.kind not in "iu" or len(rows) == 0 or
            rows[0] < 0 or rows[-1] >= dataset.size or
            not np.all(rows[1:] > rows[:-1])):
        raise ValueError("Expected sorted unique valid development rows.")
    if not dataset.arrays["isSupervisedEligible"][rows].all():
        raise ValueError("All selected rows must be supervised.")
    return rows


def buildTeacherForcedDataset(dataset, rows, experiment, batchSize, seed, shuffle):
    """Keras PyDataset with globally shuffled mixed-field rows and no dropped tail.

    Dataset arrays are already in RAM. Only current-batch features and shifted
    targets are materialized. A fresh instance is used for every fit.
    """
    import tensorflow as tf
    from .prepareData import buildTeacherForcingInputs

    rows = validateDevelopmentRows(dataset, rows)
    if batchSize < 1:
        raise ValueError("Batch size must be positive.")
    if shuffle and dataset.partition != "train":
        raise ValueError("Validation ordering must be fixed.")

    class TeacherForcedDataset(tf.keras.utils.PyDataset):
        def __init__(self):
            super().__init__(workers=1, use_multiprocessing=False, max_queue_size=1)
            self.epoch = 0
            self.order = self.makeOrder()

        def makeOrder(self):
            if not shuffle:
                return rows
            return np.random.default_rng(np.random.SeedSequence([seed, self.epoch])).permutation(rows)

        def __len__(self):
            return math.ceil(len(rows) / batchSize)

        def __getitem__(self, index):
            if not 0 <= index < len(self):
                raise IndexError(index)
            selected = self.order[index*batchSize:(index+1)*batchSize]
            batch = dataset.batch(selected, experiment, "sequential", encoderView="jointDevelopment")
            decoder, targets = buildTeacherForcingInputs(batch["X"], batch["targetReconstructed"])
            return (batch["X"], decoder), targets

        def on_epoch_end(self):
            if shuffle:
                self.epoch += 1
                self.order = self.makeOrder()

    return TeacherForcedDataset()


def buildForecastValidationFactory(dataset, rows, experiment, batchSize):
    """Return a restartable M3 validation iterator; references are scoring-only."""
    if dataset.partition != "validation" or batchSize < 1:
        raise ValueError("Expected Validation and a positive batch size.")
    rows = validateDevelopmentRows(dataset, rows)

    def batches():
        for start in range(0, len(rows), batchSize):
            batch = dataset.batch(rows[start:start+batchSize], experiment, "sequential", encoderView="causalM3")
            yield batch["X"], batch["targetObserved"], batch["targetObservedMask"]

    return batches


def buildTrainingCallbacks(encoderModel, decoderModel, modelConfiguration,
                           trainingConfiguration, schedulerConfiguration,
                           earlyStoppingConfiguration, forecastValidationFactory,
                           historyPath, trial=None):
    """One callback chain per fit; scheduler and best weights use the same metric."""
    import tensorflow as tf
    from . import seq2seq

    monitor = trainingConfiguration["selectionMetric"]
    if monitor != SELECTION_METRIC:
        raise ValueError("This protocol selects by forecast-consistent validation RRMSE.")
    minimumLearningRate = seq2seq.calculateMinimumLearningRate(
        modelConfiguration["learningRate"], schedulerConfiguration["factor"],
        schedulerConfiguration["maximumReductions"])
    autoregressive = seq2seq.AutoregressiveValidation(encoderModel, decoderModel,
        modelConfiguration["decoderSteps"], forecastValidationFactory)
    scheduler = tf.keras.callbacks.ReduceLROnPlateau(monitor=monitor, mode="min",
        factor=schedulerConfiguration["factor"], patience=schedulerConfiguration["patience"],
        min_delta=schedulerConfiguration["minDelta"], min_lr=minimumLearningRate, verbose=0)
    earlyStopping = seq2seq.EarlyStoppingAfterMinimumLR(monitor=monitor,
        patience=earlyStoppingConfiguration["patience"], minDelta=earlyStoppingConfiguration["minDelta"],
        minimumLearningRate=minimumLearningRate, restoreBestWeights=True,
        activateAtMinimumLR=True, verbose=0)

    class EpochReport(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if logs is None or monitor not in logs:
                raise ValueError("Missing autoregressive validation metric.")
            for name in ("loss", "val_loss", monitor):
                if not math.isfinite(float(logs[name])):
                    raise FloatingPointError(f"Nonfinite {name}.")
            logs["effective_learning_rate"] = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
            if trial is not None:
                trial.report(float(logs[monitor]), step=epoch)
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch {epoch+1}: {monitor}={logs[monitor]:.4f}, val_loss={logs['val_loss']:.6f}", flush=True)

    callbacks = [autoregressive, scheduler, earlyStopping, EpochReport(),
                 tf.keras.callbacks.CSVLogger(str(historyPath), append=False)]
    return callbacks, earlyStopping, minimumLearningRate


def buildObjective(trainData, validationData, trainRows, validationRows, experiment,
                   modelConfiguration, trainingConfiguration, schedulerConfiguration,
                   earlyStoppingConfiguration, searchSpace, trialDirectory):
    """Create the Optuna objective; one uninterrupted model.fit per trial."""
    if trainData.partition != "train" or validationData.partition != "validation":
        raise ValueError("Expected the frozen Train and Validation partitions.")
    trainRows = validateDevelopmentRows(trainData, trainRows)
    validationRows = validateDevelopmentRows(validationData, validationRows)
    trialDirectory = Path(trialDirectory)
    trialDirectory.mkdir(parents=True, exist_ok=True)

    def objective(trial):
        import tensorflow as tf
        from . import seq2seq

        effective = suggestModelConfiguration(trial, modelConfiguration, searchSpace)
        trialPath = trialDirectory / f"trial_{trial.number:04d}"
        trialPath.mkdir(exist_ok=False)
        writeJson(trialPath / "modelConfiguration.json", effective)
        seed = trainingConfiguration["randomSeed"]
        batchSize = trainingConfiguration["batchSize"]
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        try:
            trainDataset = buildTeacherForcedDataset(trainData, trainRows, experiment, batchSize, seed, True)
            validationDataset = buildTeacherForcedDataset(validationData, validationRows, experiment, batchSize, seed, False)
            forecastFactory = buildForecastValidationFactory(validationData, validationRows, experiment,
                                                             trainingConfiguration["inferenceBatchSize"])
            trainingModel, encoderModel, decoderModel = seq2seq.buildModels(**effective)
            callbacks, stopper, minimumLR = buildTrainingCallbacks(encoderModel, decoderModel, effective,
                trainingConfiguration, schedulerConfiguration, earlyStoppingConfiguration, forecastFactory,
                trialPath / "history.csv", trial=trial)
            trial.set_user_attr("minimumLearningRate", minimumLR)
            trial.set_user_attr("modelParameters", trainingModel.count_params())
            history = trainingModel.fit(trainDataset, validation_data=validationDataset,
                epochs=trainingConfiguration["maximumEpochs"], callbacks=callbacks, shuffle=False, verbose=0)
            score = float(stopper.bestValue)
            if not math.isfinite(score) or stopper.bestEpoch is None:
                raise FloatingPointError("No finite validation epoch.")
            # EarlyStoppingAfterMinimumLR restores the selected epoch on normal termination.
            bestIndex = stopper.bestEpoch - 1
            trial.set_user_attr("bestEpoch", stopper.bestEpoch)
            trial.set_user_attr("epochsRun", len(history.epoch))
            trial.set_user_attr("teacherForcedValLossAtBestEpoch", float(history.history["val_loss"][bestIndex]))
            trial.set_user_attr("validationReferenceCount", int(history.history["val_autoregressive_count"][bestIndex]))
            writeJson(trialPath / "result.json", {"trialNumber": trial.number, "bestEpoch": stopper.bestEpoch,
                "epochsRun": len(history.epoch), "selectionMetric": SELECTION_METRIC, "value": score,
                "minimumLearningRate": minimumLR, "modelConfiguration": effective})
            return score
        except FloatingPointError as error:
            trial.set_user_attr("numericalFailure", str(error))
            raise
        finally:
            tf.keras.backend.clear_session()
            gc.collect()

    return objective


def openStudy(directory, studyName, protocol, samplerSeed, initialParameters):
    """Open a coordinator-owned SQLite study bound to one immutable protocol.

    Running trials left by interruption require explicit recovery. A resumed
    TPE sampler is reseeded; exact uninterrupted proposal order is not promised.
    """
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    protocolPath = directory / "studyProtocol.json"
    fingerprint = canonicalDigest(protocol)
    if protocolPath.exists():
        if canonicalDigest(json.loads(protocolPath.read_text())) != fingerprint:
            raise ValueError("Study protocol changed. Preserve the existing study directory before changing its protocol.")
    elif (directory / "study.sqlite3").exists():
        raise ValueError("Existing database has no protocol file.")
    else:
        writeJson(protocolPath, protocol)
    study = optuna.create_study(study_name=studyName, storage=f"sqlite:///{directory / 'study.sqlite3'}",
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=samplerSeed, n_startup_trials=10,
                                                   constant_liar=protocol.get("sampler", {}).get("constantLiar", False)),
        pruner=optuna.pruners.NopPruner(), load_if_exists=True)
    stored = study.user_attrs.get("protocolSha256")
    if stored is None and not study.trials:
        study.set_user_attr("protocolSha256", fingerprint)
    elif stored != fingerprint:
        raise ValueError("Database protocol fingerprint mismatch.")
    if study.direction != optuna.study.StudyDirection.MINIMIZE:
        raise ValueError("Unexpected study direction.")
    if not study.trials:
        study.enqueue_trial(initialParameters)
    return study


def remainingTrials(study, totalTrialBudget):
    """Count attempted trials, including failures; waiting trials still need execution."""
    from optuna.trial import TrialState
    if totalTrialBudget < 1:
        raise ValueError("Trial budget must be positive.")
    if study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        raise RuntimeError("A trial is RUNNING. Ensure no worker is active and explicitly mark an interrupted trial failed before resuming.")
    attempted = sum(t.state.is_finished() for t in study.get_trials(deepcopy=False))
    return max(0, totalTrialBudget - attempted)
