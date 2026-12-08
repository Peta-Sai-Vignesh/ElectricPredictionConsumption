"""Load the UCI household power data and create an hourly kWh series."""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

UCI_DOWNLOAD_URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)
RAW_FILENAME = "household_power_consumption.txt"


def download_dataset(dataset_dir: Path) -> Path:
    """Download and extract the official UCI archive if the raw file is absent."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    destination = dataset_dir / RAW_FILENAME
    if destination.exists():
        return destination

    request = urllib.request.Request(
        UCI_DOWNLOAD_URL, headers={"User-Agent": "ElectricityConsumptionPrediction/1.0"}
    )
    temporary_archive = dataset_dir / ".uci_dataset.zip.part"
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            with temporary_archive.open("wb") as target:
                shutil.copyfileobj(response, target, length=1024 * 1024)

        with zipfile.ZipFile(temporary_archive) as archive:
            member = next(
                (name for name in archive.namelist() if name.endswith(RAW_FILENAME)), None
            )
            if member is None:
                raise FileNotFoundError(f"{RAW_FILENAME} was not found in the UCI archive.")
            with archive.open(member) as source, destination.open("wb") as target:
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)
    finally:
        temporary_archive.unlink(missing_ok=True)
    return destination


def load_hourly_consumption(path: Path) -> tuple[pd.Series, dict[str, int | float]]:
    """Read raw minute readings and estimate hourly energy as mean kW x one hour."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download the UCI archive and place "
            f"{RAW_FILENAME} in the dataset/ folder."
        )

    frame = pd.read_csv(
        path,
        sep=";",
        usecols=["Date", "Time", "Global_active_power"],
        na_values=["?", ""],
        low_memory=False,
    )
    raw_row_count = len(frame)
    frame["timestamp"] = pd.to_datetime(
        frame["Date"].astype("string") + " " + frame["Time"].astype("string"),
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    frame["Global_active_power"] = pd.to_numeric(
        frame["Global_active_power"], errors="coerce"
    )

    invalid_timestamps = int(frame["timestamp"].isna().sum())
    frame = frame.dropna(subset=["timestamp"])
    duplicate_timestamps = int(frame["timestamp"].duplicated().sum())
    frame = frame.drop_duplicates(subset="timestamp", keep="first")
    invalid_power = int(
        (frame["Global_active_power"].notna()
         & ((frame["Global_active_power"] < 0) | (frame["Global_active_power"] > 20))).sum()
    )
    frame.loc[
        (frame["Global_active_power"] < 0) | (frame["Global_active_power"] > 20),
        "Global_active_power",
    ] = pd.NA
    missing_power = int(frame["Global_active_power"].isna().sum())
    frame = frame.dropna(subset=["Global_active_power"])

    minute_power = frame.set_index("timestamp")["Global_active_power"].sort_index()
    hourly_kwh = minute_power.resample("h").mean()
    full_index = pd.date_range(hourly_kwh.index.min(), hourly_kwh.index.max(), freq="h")
    hourly_kwh = hourly_kwh.reindex(full_index)
    missing_hour_bins = int(hourly_kwh.isna().sum())
    hourly_kwh = hourly_kwh.interpolate(method="time", limit=3)
    remaining_missing_hour_bins = int(hourly_kwh.isna().sum())
    hourly_kwh = hourly_kwh.dropna().astype(float)
    hourly_kwh.name = "consumption_kwh"
    hourly_kwh.index.name = "timestamp"

    if len(hourly_kwh) < 200:
        raise ValueError("Too few valid hourly records remain for time-series modeling.")

    summary: dict[str, int | float] = {
        "raw_rows": raw_row_count,
        "valid_minute_rows": len(frame),
        "duplicate_timestamps_removed": duplicate_timestamps,
        "invalid_timestamps_removed": invalid_timestamps,
        "invalid_power_values_removed": invalid_power,
        "missing_power_values_removed": missing_power,
        "hourly_rows": len(hourly_kwh),
        "hourly_missing_bins_before_interpolation": missing_hour_bins,
        "hourly_missing_bins_after_interpolation": remaining_missing_hour_bins,
        "hourly_bins_interpolated": missing_hour_bins - remaining_missing_hour_bins,
    }
    return hourly_kwh, summary