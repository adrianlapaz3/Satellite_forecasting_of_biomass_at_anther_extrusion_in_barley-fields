"""Small TensorFlow/Keras smoke tests; no project data or GPU required.

Run from the repository root:
    python 3_NDVI_Seq2Seq_modelling/tests/testSeq2Seq.py
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from seq2seq import (buildModels, buildAutoregressiveForecaster, forecastAutoregressively,
                     createLossFunction, createOptimizer, createRegularizer,
                     AutoregressiveValidation, EarlyStoppingAfterMinimumLR,
                     calculateMinimumLearningRate, saveInferenceModels)


class TestSeq2Seq(unittest.TestCase):
    def setUp(self):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)
        self.rng = np.random.default_rng(42)

    def makeModels(self, features=1, layers=1):
        return buildModels("test", 9, 12, features, hiddenSize=8,
                           numberLstmLayers=layers, dropoutRate=0.1 if layers > 1 else 0,
                           learningRate=0.001, lossType="huber", huberDelta=0.05,
                           regularizationType=None, clipNorm=0.5)

    def testArchitectureAndSharedWeights(self):
        for features in (1, 4, 8, 11):
            for layers in (1, 2):
                with self.subTest(features=features, layers=layers):
                    training, encoder, decoder = self.makeModels(features, layers)
                    x = self.rng.random((5, 9, features), dtype=np.float32)
                    d = self.rng.random((5, 12, 1), dtype=np.float32)
                    states = list(encoder(x, training=False))
                    self.assertEqual(len(states), 2*layers)
                    stepped = []
                    for t in range(12):
                        result = decoder([tf.convert_to_tensor(d[:, t:t+1, :])] + states, training=False)
                        stepped.append(np.asarray(result[0]))
                        states = list(result[1:])
                    np.testing.assert_allclose(training([x,d], training=False),
                                               np.concatenate(stepped, axis=1),
                                               rtol=2e-5, atol=2e-6)
                    for model in (encoder, decoder):
                        for weight in model.weights:
                            self.assertTrue(any(weight is w for w in training.weights))
                    hidden = 8
                    expected = (4*hidden*(features+hidden+1)
                                + 4*hidden*(1+hidden+1)
                                + (layers-1)*2*4*hidden*(2*hidden+1) + hidden+1)
                    self.assertEqual(training.count_params(), expected)

    def testAutoregressiveForecastAndSerialization(self):
        training, encoder, decoder = self.makeModels(4, 2)
        x = self.rng.random((7, 9, 4), dtype=np.float32)
        forecast = buildAutoregressiveForecaster(encoder, decoder, 12)
        predicted = forecastAutoregressively(x, encoder, decoder, 12, 3, 4,
                                             showProgress=False, forecaster=forecast)
        self.assertEqual(predicted.shape, (7,12))
        self.assertTrue(np.isfinite(predicted).all())
        states = list(encoder(x, training=False))
        previous = tf.convert_to_tensor(x[:, -1:, 0:1])
        direct = []
        for _ in range(12):
            outputs = decoder([previous]+states, training=False)
            previous, states = outputs[0], list(outputs[1:])
            direct.append(np.asarray(previous)[:,0,0])
        np.testing.assert_allclose(predicted, np.stack(direct, axis=1), atol=2e-6, rtol=2e-5)
        with tempfile.TemporaryDirectory() as directory:
            paths = saveInferenceModels(training, encoder, decoder, directory)
            newEncoder = tf.keras.models.load_model(paths["encoder"], compile=False)
            newDecoder = tf.keras.models.load_model(paths["decoder"], compile=False)
            np.testing.assert_allclose(predicted, forecastAutoregressively(
                x, newEncoder, newDecoder, 12, showProgress=False), atol=2e-6, rtol=2e-5)
            with self.assertRaises(FileExistsError):
                saveInferenceModels(training, encoder, decoder, directory)

    def testLossesOptimizersAndRegularizers(self):
        y = tf.constant([[[0.3],[0.5]], [[0.4],[0.6]]], dtype=tf.float32)
        for lossType in ("mae","mse","rmse","huber","logcosh","msle","mape","kge","kge_mse"):
            with self.subTest(loss=lossType):
                loss = createLossFunction(lossType, 0.05)
                prediction = tf.Variable(tf.fill(y.shape, 0.4))
                with tf.GradientTape() as tape:
                    value = loss(y, prediction)
                self.assertTrue(np.isfinite(np.asarray(value)).all())
                self.assertTrue(np.isfinite(np.asarray(tape.gradient(value, prediction))).all())
                restored = tf.keras.losses.deserialize(tf.keras.losses.serialize(loss))
                np.testing.assert_allclose(loss(y,prediction), restored(y,prediction))
        for optimizerType in ("adam", "adamw", "sgd", "lamb"):
            if optimizerType == "lamb" and not hasattr(tf.keras.optimizers, "Lamb"):
                with self.assertRaises(RuntimeError):
                    createOptimizer("lamb", 0.001)
            else:
                optimizer = createOptimizer(optimizerType, 0.001, clipNorm=0.5)
                self.assertAlmostEqual(float(tf.keras.backend.get_value(optimizer.learning_rate)), 0.001)
        self.assertIsNone(createRegularizer(None, 0.1, 0.1))
        self.assertIsNone(createRegularizer("L2", lambdaL2=0))
        with self.assertRaises(ValueError):
            createRegularizer("invalid", 0.1, 0.1)
        with self.assertRaises(ValueError):
            buildModels("invalid", 9,12,1,decoderFeatures=2)

    def testValidationMetric(self):
        _, encoder, decoder = self.makeModels()
        x = self.rng.random((5,9,1), dtype=np.float32)
        y = self.rng.uniform(0.2,0.9,(5,12)).astype(np.float32)
        mask = self.rng.random(y.shape) > 0.4
        y[~mask] = np.nan
        def batches():
            for rows in (slice(0,2), slice(2,5)):
                yield x[rows], y[rows], mask[rows]
        callback = AutoregressiveValidation(encoder, decoder, 12, batches)
        logs = {}
        callback.on_epoch_end(0,logs)
        predicted = forecastAutoregressively(x,encoder,decoder,12,showProgress=False)
        rmse = np.sqrt(np.mean((predicted[mask].astype(np.float64)-y[mask])**2))
        self.assertAlmostEqual(logs["val_autoregressive_rmse"], rmse, places=6)
        self.assertAlmostEqual(logs["val_autoregressive_rrmse"], 100*rmse/y[mask].astype(np.float64).mean(), places=4)
        self.assertEqual(logs["val_autoregressive_count"], mask.sum())

    def testBestWeightsRestoredAtEpochLimit(self):
        training, _, _ = self.makeModels()
        stopper = EarlyStoppingAfterMinimumLR(monitor="val_loss", patience=2,
                                              minimumLearningRate=1e-5, verbose=0)
        stopper.set_model(training)
        stopper.on_train_begin()
        best = training.get_weights()
        stopper.on_epoch_end(0,{"val_loss":0.1})
        training.set_weights([w + 0.01 for w in best])
        stopper.on_epoch_end(1,{"val_loss":0.2})
        stopper.on_train_end()
        self.assertEqual(stopper.bestEpoch,1)
        for actual, expected in zip(training.get_weights(),best):
            np.testing.assert_array_equal(actual,expected)

    def testSingleFitSchedulerAndEarlyStopping(self):
        training, _, _ = self.makeModels()
        x = self.rng.random((8,9,1),dtype=np.float32)
        y = self.rng.random((8,12,1),dtype=np.float32)
        d = np.concatenate([x[:,-1:,0:1],y[:,:-1]],axis=1)
        minimum = calculateMinimumLearningRate(0.001,0.5,1)
        class FixedMetric(tf.keras.callbacks.Callback):
            def on_epoch_end(self,epoch,logs=None):
                logs["controlled_metric"] = 1.0
        scheduler = tf.keras.callbacks.ReduceLROnPlateau(monitor="controlled_metric",mode="min",
                    factor=0.5,patience=1,min_lr=minimum, min_delta=0.0)
        stopper = EarlyStoppingAfterMinimumLR(monitor="controlled_metric",patience=1,
                    minimumLearningRate=minimum,verbose=0)
        ds = tf.data.Dataset.from_tensor_slices(((x,d),y)).batch(4)
        options = tf.data.Options()
        options.threading.private_threadpool_size = 1
        ds = ds.with_options(options)
        history = training.fit(ds, epochs=5, callbacks=[FixedMetric(),scheduler,stopper],verbose=0)
        self.assertLess(len(history.epoch),5)
        self.assertAlmostEqual(float(tf.keras.backend.get_value(training.optimizer.learning_rate)),minimum,places=7)
        self.assertEqual(stopper.bestEpoch,1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
