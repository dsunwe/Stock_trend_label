"""Focused implementation checks for fold-only preprocessing and saved models."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd

import run_experiment as engine


class PipelineChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = json.loads((engine.HERE / "protocol.json").read_text())
        n = 150
        dates = pd.bdate_range("2018-01-01", periods=n + 6)
        r = np.arange(n, dtype=float)
        cls.frame = pd.DataFrame({
            "Date": dates[:n], "ActualLabelEnd": dates[5:n+5], "AdministrativeEnd": dates[6:n+6],
            "S": np.sin(r / 5) / 100, "S_L2": 0.0,
            "Daily_Return": np.cos(r / 7) / 100, "Momentum_5": np.sin(r / 8) / 30,
            "EMA8_13_State": (r % 9 > 4).astype(int), "Volatility_20": 0.02 + r / 10000,
            "Drawdown": -r / 1000, "Volume_Ratio": 1 + np.cos(r / 4) / 10,
            "LabelL1": (r % 3 == 0).astype(int), "LabelL2": (r % 4 < 2).astype(int)})

    def task(self, model, representation, input_set, label="L1"):
        return {"asset": "SYNTHETIC", "period": "development", "fold": 1,
                "label": label, "model": model, "representation": representation, "input": input_set}

    def test_representation_dimensions_and_l2_zero(self):
        self.assertEqual(engine.raw_input(self.frame, "L1", "main", "M0").shape[1], 1)
        self.assertEqual(engine.raw_input(self.frame, "L1", "main", "M1").shape[1], 7)
        self.assertEqual(engine.raw_input(self.frame, "L1", "sensitivity", "M0").shape[1], 2)
        x = engine.raw_input(self.frame, "L1", "sensitivity", "M1")
        self.assertEqual(x.shape[1], 7)
        self.assertNotIn("Volatility_20", x.columns)
        self.assertTrue((engine.raw_input(self.frame, "L2", "main", "M1").S == 0).all())
        with self.assertRaises(AssertionError):
            engine.raw_input(self.frame, "L2", "sensitivity", "M1")

    def test_training_only_transforms_and_serialization(self):
        train = list(range(100))
        for model in ("LR", "XGBoost"):
            for representation in ("main", "sensitivity"):
                for input_set in ("M0", "M1"):
                    with self.subTest(model=model, representation=representation, input_set=input_set):
                        task = self.task(model, representation, input_set)
                        candidate = self.plan["training"][model]["candidates"][0]
                        pipeline, record = engine.fit_pipeline(task, candidate, self.frame, train, self.plan)
                        raw_train = engine.raw_input(self.frame.iloc[train], "L1", representation, input_set)
                        np.testing.assert_allclose(record["imputer_statistics"], raw_train.median().to_numpy())
                        self.assertEqual(record["class_counts"], [66, 34])
                        self.assertEqual(record["train_end"], self.frame.Date.iloc[99].strftime("%Y-%m-%d"))
                        extreme = self.frame.iloc[100:].copy()
                        extreme["S"] = 1000
                        x = engine.raw_input(extreme, "L1", representation, input_set)
                        before = pipeline.named_steps["imputer"].statistics_.copy()
                        p = engine.probability(pipeline, x)
                        np.testing.assert_array_equal(before, pipeline.named_steps["imputer"].statistics_)
                        self.assertTrue(np.isfinite(p).all())
                        with tempfile.TemporaryDirectory() as directory:
                            path = Path(directory) / "model.joblib"
                            joblib.dump(pipeline, path)
                            np.testing.assert_array_equal(p, engine.probability(joblib.load(path), x))

    def test_missing_column_and_one_class_rejected(self):
        broken = self.frame.copy()
        broken["S"] = np.nan
        with self.assertRaises(AssertionError):
            engine.raw_input(broken, "L1", "main", "M0")
        broken = self.frame.copy()
        broken["LabelL1"] = 1
        with self.assertRaises(AssertionError):
            engine.fit_pipeline(self.task("LR", "main", "M0"), {"C": 0.005}, broken, list(range(100)), self.plan)

    def test_frozen_sample_budget_and_purge(self):
        tasks = engine.enumerate_tasks(["AAPL"], self.plan)
        self.assertEqual(len(tasks), 66)
        self.assertEqual(sum(t["model"] != "Constant" for t in tasks), 60)
        self.assertEqual(len({engine.task_id(t) for t in tasks}), 66)
        splits = engine.normalized_splits(engine.load_frame("AAPL"), self.plan)
        self.assertEqual([s["fold"] for s in splits], [1, 2, 3, 4, 5, 6])
        for outer in splits:
            for split in [outer, *outer["inner_splits"]]:
                self.assertLess(split["max_train_administrative_end"], split["test_start"])


if __name__ == "__main__":
    unittest.main()
