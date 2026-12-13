"""Fast checks for the validation design and submitted tables. No download needed."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from data import split_rows
from run import gains

RESULTS = Path(__file__).parent / "results"


class ProjectTests(unittest.TestCase):
    def test_splits(self):
        pool = pd.DataFrame({
            "State": ["NC", "CA", "VA", "TX", "WA"] * 8,
            "Year": [2016, 2019, 2020, 2021, 2022] * 8,
            "Severity": [1, 2, 3, 4] * 10,
        })
        train, val = split_rows(pool, "random")
        self.assertTrue(train.index.intersection(val.index).empty)
        self.assertEqual(val.Severity.value_counts().to_dict(), {1: 2, 2: 2, 3: 2, 4: 2})
        train, val = split_rows(pool, "temporal")
        self.assertEqual(set(train.Year), {2016, 2019})
        self.assertEqual(set(val.Year), {2021, 2022})
        train, val = split_rows(pool, "state")
        self.assertEqual(set(val.State), {"NC", "VA"})
        self.assertTrue(set(train.State).isdisjoint(val.State))

    def test_reported_metrics(self):
        summary = pd.read_csv(RESULTS / "summary.csv")
        self.assertEqual(len(summary), 24)
        counts = pd.read_csv(RESULTS / "confusion.csv")
        for row in summary.itertuples():
            rows = counts[(counts.split == row.split) & (counts.feature_set == row.feature_set)]
            cm = rows.sort_values("actual_vs_predicted")[["1", "2", "3", "4"]].to_numpy()
            self.assertEqual(cm.shape, (4, 4))
            self.assertEqual(cm.sum(), row.n_eval)
            self.assertAlmostEqual(np.trace(cm) / cm.sum(), row.accuracy)
            self.assertAlmostEqual(cm[2:, 2:].sum() / cm[2:].sum(), row.high_recall)
            self.assertAlmostEqual(cm[2:, 2:].sum() / cm[:, 2:].sum(), row.high_precision)
            self.assertEqual(cm[:2, 2:].sum(), row.false_alerts)
        pd.testing.assert_frame_equal(pd.DataFrame(gains(summary)), pd.read_csv(RESULTS / "gains.csv"))


if __name__ == "__main__":
    unittest.main()
