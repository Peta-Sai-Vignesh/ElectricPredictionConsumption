from __future__ import annotations

import unittest
from datetime import timedelta

import numpy as np
import pandas as pd

from src.feature_engineering import create_latest_prediction_row, create_supervised_data


class FeatureEngineeringTests(unittest.TestCase):
    def setUp(self) -> None:
        self.hourly = pd.Series(
            np.arange(1, 241, dtype=float),
            index=pd.date_range("2020-01-01", periods=240, freq="h"),
            name="consumption_kwh",
        )

    def test_features_use_history_and_target_is_next_hour(self) -> None:
        features, target, target_times = create_supervised_data(self.hourly)
        timestamp = self.hourly.index[180]

        self.assertEqual(target_times[features.index.get_loc(timestamp)], timestamp + timedelta(hours=1))
        self.assertEqual(features.loc[timestamp, "lag_1"], self.hourly.loc[timestamp])
        self.assertEqual(features.loc[timestamp, "lag_2"], self.hourly.iloc[179])
        self.assertEqual(features.loc[timestamp, "rolling_mean_3h"], self.hourly.iloc[178:181].mean())
        self.assertEqual(target.loc[timestamp], self.hourly.iloc[181])

        changed_future = self.hourly.copy()
        changed_future.iloc[181:] += 1000
        changed_features, changed_target, _ = create_supervised_data(changed_future)
        pd.testing.assert_series_equal(features.loc[timestamp], changed_features.loc[timestamp])
        self.assertNotEqual(target.loc[timestamp], changed_target.loc[timestamp])

    def test_latest_prediction_row_uses_last_observed_hour(self) -> None:
        row, prediction_time = create_latest_prediction_row(self.hourly)

        self.assertEqual(prediction_time, self.hourly.index[-1] + timedelta(hours=1))
        self.assertEqual(row.loc[0, "lag_1"], self.hourly.iloc[-1])
        self.assertEqual(row.loc[0, "lag_168"], self.hourly.iloc[-168])
        self.assertEqual(row.loc[0, "rolling_mean_24h"], self.hourly.iloc[-24:].mean())

    def test_latest_prediction_rejects_missing_recent_hour(self) -> None:
        incomplete = self.hourly.copy()
        incomplete.iloc[-10] = float("nan")

        with self.assertRaisesRegex(ValueError, "latest 168 hours"):
            create_latest_prediction_row(incomplete)


if __name__ == "__main__":
    unittest.main()