"""Statistical correctness tests against direct repeated-row calculations."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from summarize_experiment import (EFFECTS, INCREMENTS, apply_holm, holm, inference,
                                  indices_to_weights, paired_ba_increment,
                                  paired_draw_indices, stable_seed,
                                  with_label_contrasts)


class FrozenStatisticsTests(unittest.TestCase):
    def test_paired_increment_equals_direct_resampled_ba(self):
        # Two assets with different imbalance; pooling them would change results.
        y = np.array([[0, 1], [0, 0], [0, 1], [1, 0], [1, 1], [1, 1], [1, 1], [1, 1]])
        p0 = np.array([[0, 1], [0, 0], [1, 1], [0, 1], [1, 0], [0, 0], [1, 1], [1, 1]])
        p1 = np.array([[1, 0], [0, 0], [0, 1], [1, 0], [1, 1], [1, 1], [0, 1], [1, 1]])
        draws = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [0, 0, 1, 3, 3, 4, 7, 7], [2, 3, 4, 5, 5, 5, 6, 1]])
        got = paired_ba_increment(y, p0, p1, indices_to_weights(draws, len(y)))
        direct = np.array([[balanced_accuracy_score(y[idx, a], p1[idx, a])
                            - balanced_accuracy_score(y[idx, a], p0[idx, a])
                            for a in range(y.shape[1])] for idx in draws])
        np.testing.assert_allclose(got, direct, atol=1e-15)
        np.testing.assert_allclose(got.mean(axis=1), direct.mean(axis=1), atol=1e-15)

    def test_fold_preservation_and_joint_class_rejection(self):
        folds = np.array([1] * 5 + [2] * 5)
        # Cell 1 is rare; retaining a draw just because cell 0 is valid is wrong.
        y = np.array([[0, 0], [1, 0], [0, 0], [1, 0], [0, 1],
                      [1, 0], [0, 0], [1, 0], [0, 0], [1, 0]])
        draws, meta = paired_draw_indices(folds, y, 2, 60, stable_seed("development", 2))
        self.assertGreater(meta["rejected_draws"], 0)
        self.assertEqual(meta["attempted_draws"], meta["retained_replicates"] + meta["rejected_draws"])
        self.assertTrue(np.all(draws[:, :5] < 5))
        self.assertTrue(np.all(draws[:, 5:] >= 5))
        counts = y[draws].sum(axis=1)
        self.assertTrue(np.all((counts > 0) & (counts < 10)))
        again, second_meta = paired_draw_indices(folds, y, 2, 60, stable_seed("development", 2))
        np.testing.assert_array_equal(draws, again)
        self.assertEqual(meta, second_meta)
        # A permanently missing class cannot be quietly changed to BA=.5.
        with self.assertRaises(RuntimeError):
            paired_draw_indices(folds, np.zeros_like(y), 2, 5, 1)

    def test_candidate_major_rng_order_against_manual_blocks(self):
        # Use block length equal to fold length so every draw contains both
        # classes; rejection cannot mask a generator-order bug.
        folds = np.array([1] * 4 + [2] * 4)
        y = np.array([0, 1, 0, 1, 1, 0, 1, 0])[:, None]
        seed = stable_seed("development", 4)
        draws, meta = paired_draw_indices(folds, y, 4, 5, seed)
        rng = np.random.default_rng(seed)
        manual = []
        for _ in range(5):
            first = int(rng.integers(0, 4))
            second = int(rng.integers(0, 4))
            manual.append(np.r_[(first + np.arange(4)) % 4, 4 + (second + np.arange(4)) % 4])
        np.testing.assert_array_equal(draws, np.array(manual))
        self.assertEqual(meta["rejected_draws"], 0)

    def test_holm_families_and_pointwise_interval(self):
        np.testing.assert_allclose(holm(np.array([.04, .01, .03, .002])), [.06, .03, .06, .008])
        rows = []
        for group in ("all25", "original3", "additional22"):
            for period in ("development", "audit"):
                for rep, model, label, effect in EFFECTS:
                    rows.append({"ReportingSet": group, "Period": period, "Representation": rep,
                                 "Model": model, "Label": label, "Effect": effect, "BlockLength": 20,
                                 "BootstrapP": .001 if group == "additional22" else np.nan})
        adjusted = apply_holm(pd.DataFrame(rows))
        main = adjusted.loc[adjusted.ReportingSet.eq("additional22") & adjusted.Representation.eq("main")]
        secondary = adjusted.loc[adjusted.ReportingSet.eq("additional22") & adjusted.Representation.eq("sensitivity")]
        self.assertEqual(len(main), 12)
        self.assertEqual(len(secondary), 4)
        np.testing.assert_allclose(main.HolmP, .012)
        np.testing.assert_allclose(secondary.HolmP, .004)
        self.assertTrue(adjusted.loc[~adjusted.ReportingSet.eq("additional22"), "HolmP"].isna().all())
        with self.assertRaises(ValueError):
            apply_holm(pd.DataFrame(rows).iloc[:-1])
        r = inference(.1, np.array([-.1, 0, .1, .2, .3]))
        self.assertAlmostEqual(r["BootstrapP"], 5 / 6)
        self.assertAlmostEqual(r["CILower"], -.09)
        self.assertAlmostEqual(r["CIUpper"], .29)

    def test_cross_label_effects_preserve_pairing(self):
        x = np.arange(4 * 3 * 6).reshape(4, 3, 6) / 100
        output = with_label_contrasts(x)
        self.assertEqual(output.shape, (4, 3, 8))
        for k, model in enumerate(("LR", "XGBoost")):
            i = INCREMENTS.index(("main", model, "L1", "increment"))
            j = INCREMENTS.index(("main", model, "L2", "increment"))
            np.testing.assert_allclose(output[..., 6 + k], x[..., i] - x[..., j])


if __name__ == "__main__":
    unittest.main()
