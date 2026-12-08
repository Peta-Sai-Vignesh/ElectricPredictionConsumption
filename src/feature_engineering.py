"""Leakage-aware features for forecasting the next hourly energy value."""

from __future__ import annotations

from datetime import timedelta

import pandas as pd

FEATURE_COLUMNS = [
    "hour",
    "day",
    "day_of_week",
    "month",
    "is_weekend",
    "lag_1",
    "lag_2",
    "lag_24",
    "lag_168",
    "rolling_mean_3h",
    "rolling_mean_24h",
]


def create_supervised_data(
    hourly_kwh: pd.Series,
) -> tuple[pd.DataFrame, pd.Series, pd.DatetimeIndex]:
    """Build features at time t for target consumption at t+1."""
    values = hourly_kwh.astype(float).sort_index()
    target_times = values.index + timedelta(hours=1)
    features = pd.DataFrame(index=values.index)
    features["hour"] = target_times.hour
    features["day"] = target_times.day
    features["day_of_week"] = target_times.dayofweek
    features["month"] = target_times.month
    features["is_weekend"] = (target_times.dayofweek >= 5).astype(int)
    features["lag_1"] = values
    features["lag_2"] = values.shift(1)
    features["lag_24"] = values.shift(23)
    features["lag_168"] = values.shift(167)
    features["rolling_mean_3h"] = values.rolling(window=3, min_periods=3).mean()
    features["rolling_mean_24h"] = values.rolling(window=24, min_periods=24).mean()
    target = values.shift(-1).rename("target_next_hour_kwh")

    valid = features.notna().all(axis=1) & target.notna()
    return features.loc[valid, FEATURE_COLUMNS], target.loc[valid], target_times[valid]


def create_latest_prediction_row(hourly_kwh: pd.Series) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Create a single next-hour feature row from the latest observed history."""
    values = hourly_kwh.astype(float).sort_index()
    if len(values) < 168:
        raise ValueError("At least 168 consecutive hourly observations are required.")
    recent = values.iloc[-168:]
    if recent.isna().any():
        raise ValueError("The latest 168 hours must all have valid consumption values.")
    expected_index = pd.date_range(recent.index[0], recent.index[-1], freq="h")
    if not recent.index.equals(expected_index):
        raise ValueError("The latest 168 observations must be hourly and consecutive.")

    prediction_time = values.index[-1] + timedelta(hours=1)
    row = pd.DataFrame(
        [{
            "hour": prediction_time.hour,
            "day": prediction_time.day,
            "day_of_week": prediction_time.dayofweek,
            "month": prediction_time.month,
            "is_weekend": int(prediction_time.dayofweek >= 5),
            "lag_1": values.iloc[-1],
            "lag_2": values.iloc[-2],
            "lag_24": values.iloc[-24],
            "lag_168": values.iloc[-168],
            "rolling_mean_3h": values.iloc[-3:].mean(),
            "rolling_mean_24h": values.iloc[-24:].mean(),
        }],
        columns=FEATURE_COLUMNS,
    )
    return row, prediction_time