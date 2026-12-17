"""Tests for the shared Optuna workflow; TensorFlow checks are optional locally."""
import importlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import optuna

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
module = importlib.import_module("3_NDVI_Seq2Seq_modelling.src.hyperparameterOptimization")


class OptimizationTests(unittest.TestCase):
    def testEffectiveConfiguration(self):
        base = {"hiddenSize": 128, "learningRate": 0.001, "lambdaL2": 0.0001, "numberLstmLayers": 1}
        space = {"hiddenSize": {"type": "categorical", "choices": [32, 128]},
                 "learningRate": {"type": "float", "low": 0.0001, "high": 0.02, "log": True},
                 "lambdaL2": {"type": "float", "low": 1e-6, "high": 1e-3, "log": True}}
        trial = optuna.trial.FixedTrial({"hiddenSize": 32, "learningRate": 0.01, "lambdaL2": 1e-5})
        effective = module.suggestModelConfiguration(trial, base, space)
        self.assertEqual(effective, {"hiddenSize": 32, "learningRate": 0.01, "lambdaL2": 1e-5, "numberLstmLayers": 1})
        self.assertEqual(base["hiddenSize"], 128)

    def testDevelopmentRows(self):
        dataset = SimpleNamespace(partition="train", size=4, arrays={"isSupervisedEligible": np.array([True, False, True, True])})
        np.testing.assert_array_equal(module.validateDevelopmentRows(dataset, [0, 2, 3]), [0, 2, 3])
        for rows in ([0, 1], [2, 2], [3, 0], [-1], [4], []):
            with self.assertRaises(ValueError):
                module.validateDevelopmentRows(dataset, rows)
        dataset.partition = "test"
        with self.assertRaises(ValueError):
            module.validateDevelopmentRows(dataset, [0])

    def testRestartableValidation(self):
        class MockData:
            partition = "validation"
            size = 5
            arrays = {"isSupervisedEligible": np.ones(5, dtype=bool)}
            def batch(self, rows, experiment, representation, encoderView):
                assert encoderView == "causalM3" and representation == "sequential"
                return {"X": rows[:, None, None].astype(np.float32), "targetObserved": np.zeros((len(rows), 12)),
                        "targetObservedMask": np.ones((len(rows), 12), dtype=bool)}
        factory = module.buildForecastValidationFactory(MockData(), np.arange(5), "E1", 2)
        for _ in range(2):
            batches = list(factory())
            self.assertEqual([len(x) for x, _, _ in batches], [2, 2, 1])
            np.testing.assert_array_equal(np.concatenate([x[:, 0, 0] for x, _, _ in batches]), np.arange(5))

    def testStudyPersistenceAndProtocol(self):
        with tempfile.TemporaryDirectory() as temp:
            config = {"experiment": "E1", "seed": 42}
            study = module.openStudy(temp, "E1", config, 42, {"x": 0.3})
            self.assertEqual(module.remainingTrials(study, 3), 3)
            study.optimize(lambda trial: trial.suggest_float("x", 0., 1.)**2, n_trials=2)
            reopened = module.openStudy(temp, "E1", config, 42, {"x": 0.3})
            self.assertEqual(len(reopened.trials), 2)
            self.assertEqual(module.remainingTrials(reopened, 3), 1)
            self.assertAlmostEqual(reopened.trials[0].params["x"], 0.3)
            with self.assertRaises(ValueError):
                module.openStudy(temp, "E1", {**config, "seed": 43}, 42, {"x": 0.3})
            running = reopened.ask()
            with self.assertRaises(RuntimeError):
                module.remainingTrials(reopened, 3)
            reopened.tell(running, state=optuna.trial.TrialState.FAIL)
            self.assertEqual(module.remainingTrials(reopened, 3), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
