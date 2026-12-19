import unittest

import numpy as np
import pandas as pd
from regression_reference import numeric_proxy, residual_offsets
from run import MEMBERS, seed_task

from regression import recipe_for


class RegressionTests(unittest.TestCase):
    def test_eight_seed_heads(self):
        metadata = {"train": {"rows": 65}, "text_limits": {}}
        recipes = [recipe_for(seed_task(metadata, seed)) for seed in range(42, 50)]
        self.assertEqual(list(MEMBERS), list(range(42, 50)))
        self.assertEqual({m["weight"] for m in MEMBERS.values()}, {1 / 8})
        self.assertEqual(
            [r.loss for r in recipes], ["cumbce"] * 2 + ["log_pinball"] * 2 + ["cumbce"] * 2 + ["pinball"] * 2
        )
        self.assertTrue(all(r.interval_power == 0.5 and r.dense_grid for r in recipes[:2]))
        self.assertTrue(all(r.grid == "uniform" and r.dense_grid for r in recipes[4:6]))
        self.assertEqual([r.residual and r.relative_residual for r in recipes], [False] * 6 + [True] * 2)
        self.assertTrue(all(r.max_updates == 18 for r in recipes))

    def test_only_residual_offsets_extrapolate(self):
        rows = pd.DataFrame({"a": [20, 50, 30, 90, 100, 100], "b": [10, 30, 0, 50, 20, 20]})
        pool = np.arange(4)
        labels = np.array([10.0, 20.0, 30.0, 40.0])
        query = np.array([4, 5])
        printed = np.array([40.0, 39.0])
        self.assertEqual(numeric_proxy(rows, pool, labels)[0], "a - b")
        offsets = residual_offsets(rows, pool, query, labels, printed)
        np.testing.assert_array_equal(offsets, [80, 39])
        np.testing.assert_array_equal(printed, [40, 39])
        rows.loc[5] = [-1e6, 1e6]
        self.assertEqual(residual_offsets(rows, pool, query, labels, printed)[0], 80)
