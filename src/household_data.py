"""Validate, merge, and persist user-supplied hourly household readings."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

HOUSEHOLD_COLUMNS = ["timestamp", "consumption_kwh"]


def is_public_cloud_request(url: str | None, cloud_environment: str | None = None) -> bool:
    """Detect Community Cloud so personal household data stays session-scoped there."""
    if (cloud_environment or "").strip().lower() in {"1", "true", "yes"}:
        return True
    hostname = urlparse(url or "").hostname or ""
    return hostname.lower().endswith(".streamlit.app")


def normalize_household_readings(
    records: pd.DataFrame,
) -> tuple[pd.Series, dict[str, int]]:
    """Return sorted hourly kWh readings, interpolating only gaps up to 3 hours."""
    frame = records.copy()
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    missing_columns = set(HOUSEHOLD_COLUMNS) - set(frame.columns)
    if missing_columns:
        expected = ", ".join(HOUSEHOLD_COLUMNS)
        raise ValueError(f"CSV must include these columns: {expected}.")

    timestamps = pd.to_datetime(frame["timestamp"], errors="coerce")
    consumption = pd.to_numeric(frame["consumption_kwh"], errors="coerce")
    valid = timestamps.notna() & consumption.notna() & np.isfinite(consumption) & (consumption >= 0)
    invalid_rows = int((~valid).sum())
    frame = pd.DataFrame(
        {"timestamp": timestamps.loc[valid], "consumption_kwh": consumption.loc[valid]}
    )
    if frame.empty:
        raise ValueError("No valid non-negative hourly kWh readings were found.")
    if not frame["timestamp"].eq(frame["timestamp"].dt.floor("h")).all():
        raise ValueError("Every timestamp must be at the start of an hour, such as 2026-01-15 14:00.")

    duplicate_rows = int(frame["timestamp"].duplicated().sum())
    frame = frame.drop_duplicates("timestamp", keep="last").sort_values("timestamp")
    series = frame.set_index("timestamp")["consumption_kwh"].astype(float)
    full_index = pd.date_range(series.index.min(), series.index.max(), freq="h")
    series = series.reindex(full_index)
    missing_bins = int(series.isna().sum())
    series = series.interpolate(method="time", limit=3)
    remaining_bins = int(series.isna().sum())
    series.name = "consumption_kwh"
    series.index.name = "timestamp"

    summary = {
        "input_rows": len(records),
        "invalid_rows_removed": invalid_rows,
        "duplicate_rows_replaced": duplicate_rows,
        "short_hour_gaps_interpolated": missing_bins - remaining_bins,
        "long_gap_hours_left_missing": remaining_bins,
        "valid_hourly_readings": int(series.notna().sum()),
    }
    return series, summary


def merge_household_readings(
    existing: pd.Series, incoming: pd.Series
) -> tuple[pd.Series, dict[str, int]]:
    """Merge readings by timestamp; incoming values replace existing duplicates."""
    if existing.empty:
        merged_records = incoming.rename("consumption_kwh").rename_axis("timestamp").reset_index()
    else:
        existing_records = existing.rename("consumption_kwh").rename_axis("timestamp").reset_index()
        incoming_records = incoming.rename("consumption_kwh").rename_axis("timestamp").reset_index()
        merged_records = pd.concat([existing_records, incoming_records], ignore_index=True)
    return normalize_household_readings(merged_records)


def load_saved_household_readings(path: Path) -> pd.Series:
    """Load the local household history, or return an empty series if absent."""
    if not path.exists():
        return pd.Series(dtype=float, name="consumption_kwh")
    records = pd.read_csv(path)
    return normalize_household_readings(records)[0]


def save_household_readings(series: pd.Series, path: Path) -> None:
    """Persist household readings locally as a timestamped CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    series.rename("consumption_kwh").rename_axis("timestamp").to_csv(path, header=True)