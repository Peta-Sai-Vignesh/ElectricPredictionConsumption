from __future__ import annotations

import unittest

import pandas as pd

from src.household_data import (
    is_public_cloud_request,
    merge_household_readings,
    normalize_household_readings,
)


class HouseholdDataTests(unittest.TestCase):
    def test_public_cloud_detection_uses_host_and_environment(self) -> None:
        self.assertTrue(is_public_cloud_request("https://example.streamlit.app/"))
        self.assertTrue(is_public_cloud_request("http://localhost:8501/", "true"))
        self.assertFalse(is_public_cloud_request("http://localhost:8501/", "false"))

    def test_normalize_sorts_and_interpolates_short_gap(self) -> None:
        records = pd.DataFrame(
            {
                "timestamp": ["2026-01-01 02:00", "2026-01-01 00:00"],
                "consumption_kwh": [3.0, 1.0],
            }
        )

        hourly, summary = normalize_household_readings(records)

        self.assertEqual(hourly.index[0], pd.Timestamp("2026-01-01 00:00"))
        self.assertEqual(hourly.tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(summary["short_hour_gaps_interpolated"], 1)

    def test_rejects_non_hourly_timestamps(self) -> None:
        records = pd.DataFrame(
            {"timestamp": ["2026-01-01 00:30"], "consumption_kwh": [0.4]}
        )

        with self.assertRaisesRegex(ValueError, "start of an hour"):
            normalize_household_readings(records)

    def test_long_gaps_keep_their_hourly_position(self) -> None:
        records = pd.DataFrame(
            {
                "timestamp": ["2026-01-01 00:00", "2026-01-01 05:00"],
                "consumption_kwh": [1.0, 6.0],
            }
        )

        hourly, summary = normalize_household_readings(records)

        self.assertEqual(len(hourly), 6)
        self.assertTrue(pd.isna(hourly.loc[pd.Timestamp("2026-01-01 04:00")]))
        self.assertEqual(summary["long_gap_hours_left_missing"], 1)

    def test_incoming_reading_replaces_duplicate_timestamp(self) -> None:
        existing = pd.Series(
            [0.5], index=pd.DatetimeIndex(["2026-01-01 00:00"], name="timestamp"),
            name="consumption_kwh",
        )
        incoming = pd.Series(
            [0.8], index=pd.DatetimeIndex(["2026-01-01 00:00"], name="timestamp"),
            name="consumption_kwh",
        )

        merged, summary = merge_household_readings(existing, incoming)

        self.assertEqual(merged.iloc[0], 0.8)
        self.assertEqual(summary["duplicate_rows_replaced"], 1)


if __name__ == "__main__":
    unittest.main()