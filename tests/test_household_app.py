from __future__ import annotations

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


class HouseholdPageTests(unittest.TestCase):
    def test_household_page_exposes_data_entry_controls(self) -> None:
        app = AppTest.from_file(str(APP_PATH))
        app.session_state["workspace_nav"] = "My Household"
        app.run(timeout=30)

        self.assertFalse(app.exception)
        self.assertEqual(app.segmented_control[0].value, "Upload CSV")
        self.assertEqual(len(app.file_uploader), 1)
        self.assertEqual(app.file_uploader[0].label, "Upload hourly readings CSV")

        app.file_uploader(key="household_csv_upload").upload(
            "readings.csv",
            b"timestamp,consumption_kwh\n2026-01-01 00:00,0.5\n2026-01-01 01:00,0.7\n",
        ).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertTrue(any(button.label == "Add uploaded readings" for button in app.button))
        self.assertTrue(app.dataframe)

        app.segmented_control(key="household_input_mode").set_value("Single reading").run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(app.datetime_input[0].label, "Reading hour")
        self.assertEqual(app.number_input[0].label, "Consumption (kWh)")

        app.segmented_control(key="household_input_mode").set_value("Paste CSV").run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(app.text_area[0].label, "Household readings CSV")

    def test_cloud_household_readings_stay_in_the_current_session(self) -> None:
        household_file = APP_PATH.parent / "data" / "household_hourly.csv"
        before = (
            (household_file.stat().st_size, household_file.stat().st_mtime_ns)
            if household_file.exists()
            else None
        )
        app = AppTest.from_file(str(APP_PATH))
        app.context = {"url": "https://cloud-isolation-test.streamlit.app/"}
        app.session_state["workspace_nav"] = "My Household"
        app.run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["household_hourly"].count(), 0)

        app.file_uploader(key="household_csv_upload").upload(
            "readings.csv",
            b"timestamp,consumption_kwh\n2026-01-01 00:00,0.5\n2026-01-01 01:00,0.7\n",
        ).run(timeout=30)
        app.button(key="merge_household_upload").click().run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["household_hourly"].count(), 2)

        second_session = AppTest.from_file(str(APP_PATH))
        second_session.context = {"url": "https://cloud-isolation-test.streamlit.app/"}
        second_session.session_state["workspace_nav"] = "My Household"
        second_session.run(timeout=30)
        self.assertFalse(second_session.exception)
        self.assertEqual(second_session.session_state["household_hourly"].count(), 0)

        after = (
            (household_file.stat().st_size, household_file.stat().st_mtime_ns)
            if household_file.exists()
            else None
        )
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()