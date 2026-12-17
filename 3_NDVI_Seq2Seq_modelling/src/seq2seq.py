"""LSTM encoder-decoder models for weekly NDVI forecasting.

The historical TensorFlow/Keras architecture is retained: stacked LSTMs,
corresponding encoder/decoder states, optional inter-layer dropout, a linear
scalar output and three functional models sharing the same layer objects.
Training uses complete development targets with vectorized teacher forcing.
Forecasting uses encoder inputs only and feeds back its own predictions.
Data reconstruction, sampling and experimental settings belong to other modules.
"""

from pathlib import Path
import math
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, regularizers
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tqdm.auto import tqdm


# =========================================================
# Loss functions
# =========================================================

@tf.keras.utils.register_keras_serializable(package="NDVIForecasting")
class BatchForecastLoss(tf.keras.losses.Loss):
    """Batch-level RMSE, 1-KGE or 1-KGE + weighted MSE.

    KGE is calculated over all elements of a batch, as in the historical code.
    This is a training objective, not a globally aggregated evaluation metric.
    Small positive terms stabilize gradients near zero variance or zero error.
    """

    def __init__(self, lossType="kge", mseWeight=1.0, epsilon=1e-7,
                 reduction="sum_over_batch_size", name=None, **kwargs):
        if lossType not in ("rmse", "kge", "kge_mse"):
            raise ValueError(f"Unsupported batch loss: {lossType}")
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be positive and finite.")
        if not math.isfinite(mseWeight) or mseWeight < 0:
            raise ValueError("mseWeight must be nonnegative and finite.")
        super().__init__(name=name or lossType, reduction=reduction, **kwargs)
        self.lossType = lossType
        self.mseWeight = float(mseWeight)
        self.epsilon = float(epsilon)

    def call(self, yTrue, yPred):
        yTrue = tf.reshape(tf.cast(yTrue, tf.float32), [-1])
        yPred = tf.reshape(tf.cast(yPred, tf.float32), [-1])
        epsilon = tf.cast(self.epsilon, tf.float32)
        mse = tf.reduce_mean(tf.square(yTrue - yPred))
        if self.lossType == "rmse":
            return tf.sqrt(mse + tf.square(epsilon))

        meanObserved = tf.reduce_mean(yTrue)
        meanPredicted = tf.reduce_mean(yPred)
        observedAnomaly = yTrue - meanObserved
        predictedAnomaly = yPred - meanPredicted
        stdObserved = tf.sqrt(tf.reduce_mean(tf.square(observedAnomaly)) + tf.square(epsilon))
        stdPredicted = tf.sqrt(tf.reduce_mean(tf.square(predictedAnomaly)) + tf.square(epsilon))
        covariance = tf.reduce_mean(observedAnomaly * predictedAnomaly)
        correlation = covariance / (stdObserved * stdPredicted)
        safeMean = tf.where(tf.abs(meanObserved) < epsilon,
                            tf.where(meanObserved < 0, -epsilon, epsilon), meanObserved)
        biasRatio = meanPredicted / safeMean
        variabilityRatio = stdPredicted / stdObserved
        distance = tf.sqrt(tf.square(correlation - 1.0)
                           + tf.square(biasRatio - 1.0)
                           + tf.square(variabilityRatio - 1.0)
                           + tf.square(epsilon))
        if self.lossType == "kge_mse":
            distance += self.mseWeight * mse
        return distance

    def get_config(self):
        return {**super().get_config(), "lossType": self.lossType,
                "mseWeight": self.mseWeight, "epsilon": self.epsilon}


def createLossFunction(lossType, huberDelta=1.0, kgeMseWeight=1.0):
    """Return a Keras loss for complete reconstructed development targets.

    MSLE and MAPE are retained for compatibility, but may be unsuitable for
    NDVI near zero or below zero. Their inclusion is not a search-space decision.
    """
    lossType = lossType.lower()
    factories = {
        "mae": tf.keras.losses.MeanAbsoluteError,
        "mse": tf.keras.losses.MeanSquaredError,
        "logcosh": tf.keras.losses.LogCosh,
        "msle": tf.keras.losses.MeanSquaredLogarithmicError,
        "mape": tf.keras.losses.MeanAbsolutePercentageError,
    }
    if lossType in factories:
        return factories[lossType]()
    if lossType == "huber":
        if not math.isfinite(huberDelta) or huberDelta <= 0:
            raise ValueError("huberDelta must be positive and finite.")
        return tf.keras.losses.Huber(delta=huberDelta)
    if lossType in ("rmse", "kge", "kge_mse"):
        return BatchForecastLoss(lossType=lossType, mseWeight=kgeMseWeight)
    raise ValueError(f"Unknown loss function: {lossType!r}")


# =========================================================
# Optimizers and regularization
# =========================================================

def createOptimizer(optimizerType, learningRate, weightDecay=0.004,
                    momentum=0.9, nesterov=False, clipNorm=None):
    """Create a fresh optimizer; clipNorm is the historical per-weight norm."""
    optimizerType = optimizerType.lower()
    if not math.isfinite(learningRate) or learningRate <= 0:
        raise ValueError("learningRate must be positive and finite.")
    if clipNorm is not None and (not math.isfinite(clipNorm) or clipNorm <= 0):
        raise ValueError("clipNorm must be positive or None.")
    common = dict(learning_rate=learningRate, clipnorm=clipNorm)
    if optimizerType == "adam":
        return tf.keras.optimizers.Adam(**common)
    if optimizerType == "adamw":
        return tf.keras.optimizers.AdamW(weight_decay=weightDecay, **common)
    if optimizerType == "sgd":
        return tf.keras.optimizers.SGD(momentum=momentum, nesterov=nesterov, **common)
    if optimizerType == "lamb":
        optimizerClass = getattr(tf.keras.optimizers, "Lamb", None)
        if optimizerClass is None:
            raise RuntimeError("Lamb requires a TensorFlow/Keras version exposing keras.optimizers.Lamb.")
        # Explicit zero preserves the historical intent: weightDecay applies to AdamW.
        return optimizerClass(weight_decay=0.0, **common)
    raise ValueError(f"Unknown optimizer: {optimizerType!r}")


def createRegularizer(regularizationType, lambdaL1=None, lambdaL2=None):
    """Return an L1/L2/L1L2 regularizer, or None when disabled."""
    if regularizationType is None:
        return None
    regularizationType = regularizationType.upper()
    if regularizationType == "NONE":
        return None
    l1 = 0.0 if lambdaL1 is None else float(lambdaL1)
    l2 = 0.0 if lambdaL2 is None else float(lambdaL2)
    if any(not math.isfinite(value) or value < 0 for value in (l1, l2)):
        raise ValueError("Regularization coefficients must be finite and nonnegative.")
    if regularizationType == "L1":
        return regularizers.L1(l1) if l1 else None
    if regularizationType == "L2":
        return regularizers.L2(l2) if l2 else None
    if regularizationType == "L1L2":
        return regularizers.L1L2(l1=l1, l2=l2) if l1 or l2 else None
    raise ValueError(f"Unknown regularization type: {regularizationType!r}")


# =========================================================
# LSTM encoder-decoder architecture
# =========================================================

def buildModels(modelName, encoderSteps, decoderSteps, encoderFeatures,
                decoderFeatures=1, hiddenSize=128, numberLstmLayers=1,
                dropoutRate=0.0, optimizerType="adam", learningRate=5e-3,
                weightDecay=0.004, momentum=0.9, nesterov=False,
                lossType="mae", huberDelta=1.0, regularizationType="L2",
                lambdaL1=1e-5, lambdaL2=1e-4, activityRegularization=None,
                clipNorm=1.0, kgeMseWeight=1.0, jitCompile=False):
    """Build three functional Keras models sharing encoder and decoder weights.

    Inputs to trainingModel: (B, encoderSteps, encoderFeatures) and
    (B, decoderSteps, 1). Output: (B, decoderSteps, 1).
    encoderModel returns [h1, c1, ..., hL, cL]. decoderModel accepts one
    previous NDVI plus these states and returns one NDVI plus updated states.
    NDVI must occupy encoder feature 0. No future covariates are accepted.
    Defaults mirror the original module; notebooks must supply effective settings.
    """
    for name, value in (("encoderSteps", encoderSteps), ("decoderSteps", decoderSteps),
                        ("encoderFeatures", encoderFeatures), ("hiddenSize", hiddenSize),
                        ("numberLstmLayers", numberLstmLayers)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if decoderFeatures != 1:
        raise ValueError("The decoder accepts only previous NDVI; future covariates are prohibited.")
    if not 0 <= dropoutRate < 1:
        raise ValueError("dropoutRate must be in [0, 1).")
    if activityRegularization is not None and (not math.isfinite(activityRegularization) or activityRegularization < 0):
        raise ValueError("activityRegularization must be nonnegative or None.")

    weightRegularizer = createRegularizer(regularizationType, lambdaL1, lambdaL2)
    activityRegularizer = regularizers.L2(activityRegularization) if activityRegularization else None
    optimizer = createOptimizer(optimizerType, learningRate, weightDecay, momentum, nesterov, clipNorm)
    lossFunction = createLossFunction(lossType, huberDelta, kgeMseWeight)

    # Keep the historical layer topology and regularizer placement.
    encoderLayers = [LSTM(hiddenSize, return_sequences=True, return_state=True,
                          kernel_regularizer=weightRegularizer,
                          recurrent_regularizer=weightRegularizer,
                          name=f"lstmEncoder_{i+1}_{modelName}")
                     for i in range(numberLstmLayers)]
    decoderLayers = [LSTM(hiddenSize, return_sequences=True, return_state=True,
                          kernel_regularizer=weightRegularizer,
                          recurrent_regularizer=weightRegularizer,
                          activity_regularizer=activityRegularizer if i == numberLstmLayers-1 else None,
                          name=f"lstmDecoder_{i+1}_{modelName}")
                     for i in range(numberLstmLayers)]
    useDropout = dropoutRate > 0 and numberLstmLayers > 1
    encoderDropoutLayers = [Dropout(dropoutRate, name=f"dropoutEncoder_{i+1}_{modelName}")
                            for i in range(numberLstmLayers-1)] if useDropout else []
    decoderDropoutLayers = [Dropout(dropoutRate, name=f"dropoutDecoder_{i+1}_{modelName}")
                            for i in range(numberLstmLayers-1)] if useDropout else []
    outputLayer = Dense(1, activation="linear", kernel_regularizer=weightRegularizer,
                        name=f"decoderOutput_{modelName}")

    # Training model: vectorized teacher forcing over the complete decoder.
    encoderInputs = Input(shape=(encoderSteps, encoderFeatures), name=f"encoderInputs_{modelName}")
    xEncoder = encoderInputs
    statesByLayer = []
    for i, layer in enumerate(encoderLayers):
        xEncoder, hiddenState, cellState = layer(xEncoder)
        statesByLayer.append([hiddenState, cellState])
        if useDropout and i < numberLstmLayers-1:
            xEncoder = encoderDropoutLayers[i](xEncoder)

    decoderInputs = Input(shape=(decoderSteps, 1), name=f"decoderInputs_{modelName}")
    xDecoder = decoderInputs
    for i, layer in enumerate(decoderLayers):
        xDecoder, _, _ = layer(xDecoder, initial_state=statesByLayer[i])
        if useDropout and i < numberLstmLayers-1:
            xDecoder = decoderDropoutLayers[i](xDecoder)
    decoderOutputs = outputLayer(xDecoder)
    trainingModel = Model([encoderInputs, decoderInputs], decoderOutputs,
                          name=f"trainingModel_{modelName}")
    trainingModel.compile(optimizer=optimizer, loss=lossFunction,
                          metrics=[tf.keras.metrics.RootMeanSquaredError(name="rmse")],
                          jit_compile=jitCompile)

    # Inference encoder: flattened states [h1, c1, ..., hL, cL].
    flatStates = [state for pair in statesByLayer for state in pair]
    encoderModel = Model(encoderInputs, flatStates, name=f"encoderModel_{modelName}")

    # Inference decoder: reuse the exact LSTM, dropout and output layer objects.
    previousNdvi = Input(shape=(1, 1), name=f"previousNdvi_{modelName}")
    stateInputs = []
    for i in range(numberLstmLayers):
        stateInputs.extend([Input(shape=(hiddenSize,), name=f"h_{i+1}_{modelName}"),
                            Input(shape=(hiddenSize,), name=f"c_{i+1}_{modelName}")])
    xInference = previousNdvi
    updatedStates = []
    for i, layer in enumerate(decoderLayers):
        xInference, hiddenState, cellState = layer(xInference, initial_state=stateInputs[2*i:2*i+2])
        updatedStates.extend([hiddenState, cellState])
        if useDropout and i < numberLstmLayers-1:
            xInference = decoderDropoutLayers[i](xInference)
    decoderModel = Model([previousNdvi] + stateInputs,
                         [outputLayer(xInference)] + updatedStates,
                         name=f"decoderModel_{modelName}")
    return trainingModel, encoderModel, decoderModel


# =========================================================
# Autoregressive forecasting
# =========================================================

def buildAutoregressiveForecaster(encoderModel, decoderModel, decoderSteps):
    """Compile a reusable TensorFlow graph that forecasts one batch at a time.

    Only the last encoder NDVI is supplied as the first decoder input. The
    remaining inputs are the model's own predictions. States stay in TensorFlow;
    neither observed future targets nor their masks enter this graph.
    """
    if not isinstance(decoderSteps, (int, np.integer)) or decoderSteps < 1:
        raise ValueError("decoderSteps must be a positive integer.")
    inputShape = encoderModel.input_shape
    if len(inputShape) != 3 or inputShape[1] is None or inputShape[2] is None:
        raise ValueError("Expected a fixed encoder time and feature dimension.")
    if tuple(decoderModel.inputs[0].shape[1:]) != (1, 1):
        raise ValueError("Expected a single-step NDVI decoder.")
    if len(encoderModel.outputs) != len(decoderModel.inputs)-1 or len(decoderModel.outputs) != len(decoderModel.inputs):
        raise ValueError("Incompatible encoder and decoder state interfaces.")

    @tf.function(input_signature=[tf.TensorSpec([None, inputShape[1], inputShape[2]], tf.float32)])
    def forecast(encoderInputs):
        states = list(encoderModel(encoderInputs, training=False))
        previousNdvi = encoderInputs[:, -1:, 0:1]
        predictions = []
        for _ in range(decoderSteps):
            outputs = decoderModel([previousNdvi] + states, training=False)
            previousNdvi = tf.cast(outputs[0], tf.float32)
            states = list(outputs[1:])
            predictions.append(previousNdvi[:, 0, 0])
        return tf.stack(predictions, axis=1)

    return forecast


def forecastAutoregressively(encoderInputs, encoderModel, decoderModel, decoderSteps,
                             inferenceBatchSize=512, inferenceChunkSize=20_000,
                             *, showProgress=True, forecaster=None):
    """Forecast an array in bounded batches; return float32 (N, decoderSteps).

    Pass a forecaster created by buildAutoregressiveForecaster to reuse its graph
    across field/batch calls. The chunk size controls host-side slicing and the
    batch size controls the number of trajectories evaluated by the graph.
    """
    x = np.asarray(encoderInputs)
    if x.ndim != 3 or tuple(x.shape[1:]) != tuple(encoderModel.input_shape[1:]):
        raise ValueError("Encoder input shape does not match the model.")
    if any(not isinstance(v, (int, np.integer)) or v < 1 for v in (decoderSteps, inferenceBatchSize, inferenceChunkSize)):
        raise ValueError("Forecast horizon, batch size and chunk size must be positive integers.")
    if forecaster is None:
        forecaster = buildAutoregressiveForecaster(encoderModel, decoderModel, decoderSteps)
    predictions = np.empty((len(x), decoderSteps), dtype=np.float32)
    starts = range(0, len(x), inferenceChunkSize)
    for start in tqdm(starts, total=math.ceil(len(x)/inferenceChunkSize),
                      desc="Autoregressive forecasting", unit="chunk", disable=not showProgress):
        end = min(start+inferenceChunkSize, len(x))
        for batchStart in range(start, end, inferenceBatchSize):
            batchEnd = min(batchStart+inferenceBatchSize, end)
            batch = np.asarray(x[batchStart:batchEnd], dtype=np.float32)
            if not np.isfinite(batch).all():
                raise ValueError("Nonfinite encoder inputs.")
            result = np.asarray(forecaster(batch), dtype=np.float32)
            if result.shape != (len(batch), decoderSteps) or not np.isfinite(result).all():
                raise FloatingPointError("Invalid autoregressive forecasts.")
            predictions[batchStart:batchEnd] = result
    return predictions


# =========================================================
# Training callbacks
# =========================================================

class AutoregressiveValidation(tf.keras.callbacks.Callback):
    """Optional forecast-consistent validation on a fixed development subset.

    batchFactory must be a restartable callable yielding (X, target, mask),
    with X built from the independent M3 validation encoder. Targets and masks
    are used only for scoring; they are never passed into the forecaster.
    Statistics are aggregated across all valid positions, not averaged by batch.
    Register this callback BEFORE callbacks monitoring its logged metrics.
    """
    def __init__(self, encoderModel, decoderModel, decoderSteps, batchFactory):
        super().__init__()
        if not callable(batchFactory):
            raise TypeError("batchFactory must be a callable producing fresh validation batches.")
        self.forecaster = buildAutoregressiveForecaster(encoderModel, decoderModel, decoderSteps)
        self.batchFactory = batchFactory
        self.decoderSteps = decoderSteps

    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            raise ValueError("Keras epoch logs are required.")
        squaredError = 0.0
        observedSum = 0.0
        count = 0
        for encoderInputs, target, mask in self.batchFactory():
            x = np.asarray(encoderInputs, dtype=np.float32)
            y = np.asarray(target)
            m = np.asarray(mask)
            if y.shape != (len(x), self.decoderSteps) or m.shape != y.shape or m.dtype != np.bool_:
                raise ValueError("Expected aligned (B, decoderSteps) references and Boolean masks.")
            if not np.isfinite(x).all() or not np.isfinite(y[m]).all():
                raise ValueError("Nonfinite validation inputs or valid references.")
            predicted = np.asarray(self.forecaster(x))
            if predicted.shape != y.shape or not np.isfinite(predicted).all():
                raise FloatingPointError("Nonfinite or misaligned validation forecasts.")
            observed = y[m].astype(np.float64)
            error = predicted[m].astype(np.float64) - observed
            squaredError += float(np.dot(error, error))
            observedSum += float(observed.sum())
            count += len(observed)
        if not count:
            raise ValueError("Validation contains no valid observations.")
        meanObserved = observedSum / count
        if meanObserved <= 0 or not math.isfinite(meanObserved):
            raise ValueError("RRMSE requires a positive finite mean observed NDVI.")
        rmse = math.sqrt(squaredError / count)
        logs["val_autoregressive_rmse"] = rmse
        logs["val_autoregressive_rrmse"] = 100.0 * rmse / meanObserved
        logs["val_autoregressive_count"] = count


def calculateMinimumLearningRate(learningRate, reductionFactor, maximumReductions):
    """Calculate the minimum LR from the effective trial/training configuration."""
    if not math.isfinite(learningRate) or learningRate <= 0 or not 0 < reductionFactor < 1:
        raise ValueError("Invalid initial learning rate or reduction factor.")
    if not isinstance(maximumReductions, (int, np.integer)) or maximumReductions < 0:
        raise ValueError("maximumReductions must be a nonnegative integer.")
    minimum = learningRate * reductionFactor**maximumReductions
    if minimum <= 0:
        raise ValueError("Minimum learning rate underflowed.")
    return minimum


class EarlyStoppingAfterMinimumLR(tf.keras.callbacks.Callback):
    """Track best weights from epoch one; stop after LR reaches its floor.

    With restoreBestWeights=True, restore the global best monitored weights on
    any normal fit termination, including the maximum-epoch limit. For a fixed
    learning rate, set activateAtMinimumLR=False. This callback minimizes its
    monitored metric. Place it after ReduceLROnPlateau, if used.
    """
    def __init__(self, monitor="val_loss", patience=20, minDelta=1e-5,
                 minimumLearningRate=1e-6, restoreBestWeights=True,
                 activateAtMinimumLR=True, verbose=1):
        super().__init__()
        if not isinstance(patience, (int, np.integer)) or patience < 1:
            raise ValueError("patience must be a positive integer.")
        if not math.isfinite(minDelta) or minDelta < 0 or not math.isfinite(minimumLearningRate) or minimumLearningRate <= 0:
            raise ValueError("Invalid minimum delta or minimum learning rate.")
        self.monitor = monitor
        self.patience = patience
        self.minDelta = minDelta
        self.minimumLearningRate = minimumLearningRate
        self.restoreBestWeights = restoreBestWeights
        self.activateAtMinimumLR = activateAtMinimumLR
        self.verbose = verbose

    def on_train_begin(self, logs=None):
        self.bestValue = math.inf
        self.bestEpoch = None
        self.bestWeights = None
        self.wait = 0
        self.significantBest = math.inf
        self.active = not self.activateAtMinimumLR
        self.stoppedEpoch = None

    def on_epoch_end(self, epoch, logs=None):
        if logs is None or self.monitor not in logs:
            raise ValueError(f"Missing monitored metric: {self.monitor!r}")
        value = float(logs[self.monitor])
        if not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite monitored metric: {self.monitor}")
        if value < self.bestValue:
            self.bestValue = value
            self.bestEpoch = epoch + 1
            if self.restoreBestWeights:
                self.bestWeights = self.model.get_weights()
        learningRate = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
        if not self.active:
            if learningRate <= self.minimumLearningRate * (1.0 + 1e-6):
                self.active = True
                self.significantBest = self.bestValue
                self.wait = 0
                if self.verbose:
                    print(f"Epoch {epoch+1}: minimum learning rate reached; early stopping enabled.")
            return
        if value < self.significantBest - self.minDelta:
            self.significantBest = value
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stoppedEpoch = epoch + 1
                self.model.stop_training = True

    def on_train_end(self, logs=None):
        if self.restoreBestWeights and self.bestWeights is not None:
            self.model.set_weights(self.bestWeights)
            if self.verbose:
                print(f"Restored weights from epoch {self.bestEpoch} ({self.monitor}: {self.bestValue:.6f}).")


class LossLoggingCallback(tf.keras.callbacks.Callback):
    """Print epoch metrics using a consistent number of decimal places."""
    def __init__(self, decimals=6):
        super().__init__()
        self.decimals = decimals

    def on_epoch_end(self, epoch, logs=None):
        parts = [f"Epoch {epoch+1}"]
        for name, value in (logs or {}).items():
            parts.append(f"{name}: {float(value):.{self.decimals}f}")
        print(" | ".join(parts))


def saveInferenceModels(trainingModel, encoderModel, decoderModel, outputDirectory):
    """Save shared weights and inference models after fit restores best weights."""
    directory = Path(outputDirectory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {"weights": directory / "bestModel.weights.h5",
             "encoder": directory / "encoder.keras",
             "decoder": directory / "decoder.keras"}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("Model artifacts already exist; use a new run directory.")
    trainingModel.save_weights(str(paths["weights"]))
    encoderModel.save(str(paths["encoder"]))
    decoderModel.save(str(paths["decoder"]))
    return paths
