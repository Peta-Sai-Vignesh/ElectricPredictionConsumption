"""Exploratory plots and observations generated from the real hourly dataset."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def generate_eda(hourly_kwh: pd.Series, graph_dir: Path) -> list[str]:
    graph_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    frame = hourly_kwh.rename("consumption_kwh").to_frame()
    frame["hour"] = frame.index.hour
    frame["day_of_week"] = frame.index.dayofweek
    frame["month"] = frame.index.month

    figure, axis = plt.subplots(figsize=(13, 4))
    frame["consumption_kwh"].resample("D").mean().plot(ax=axis, linewidth=0.8)
    axis.set(title="Daily mean electricity consumption over time", ylabel="kWh", xlabel="")
    figure.tight_layout()
    figure.savefig(graph_dir / "consumption_over_time.png", dpi=160)
    plt.close(figure)

    hourly_mean = frame.groupby("hour")["consumption_kwh"].mean()
    figure, axis = plt.subplots(figsize=(9, 4))
    sns.lineplot(x=hourly_mean.index, y=hourly_mean.values, marker="o", ax=axis)
    axis.set(title="Average consumption by hour of day", xlabel="Hour", ylabel="kWh")
    figure.tight_layout()
    figure.savefig(graph_dir / "hourly_pattern.png", dpi=160)
    plt.close(figure)

    daily_mean = frame.groupby("day_of_week")["consumption_kwh"].mean()
    weekday_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    figure, axis = plt.subplots(figsize=(9, 4))
    sns.barplot(x=[weekday_names[index] for index in daily_mean.index], y=daily_mean.values, ax=axis)
    axis.set(title="Average consumption by day of week", xlabel="", ylabel="kWh")
    axis.tick_params(axis="x", rotation=15)
    figure.tight_layout()
    figure.savefig(graph_dir / "daily_pattern.png", dpi=160)
    plt.close(figure)

    monthly_mean = frame.groupby("month")["consumption_kwh"].mean()
    figure, axis = plt.subplots(figsize=(9, 4))
    sns.lineplot(x=monthly_mean.index, y=monthly_mean.values, marker="o", ax=axis)
    axis.set(title="Average consumption by calendar month", xlabel="Month", ylabel="kWh")
    figure.tight_layout()
    figure.savefig(graph_dir / "monthly_pattern.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 4))
    sns.histplot(frame["consumption_kwh"], bins=60, kde=True, ax=axis)
    axis.set(title="Hourly consumption distribution", xlabel="kWh", ylabel="Hours")
    figure.tight_layout()
    figure.savefig(graph_dir / "consumption_distribution.png", dpi=160)
    plt.close(figure)

    correlation_data = frame.copy()
    correlation_data["is_weekend"] = (correlation_data["day_of_week"] >= 5).astype(int)
    figure, axis = plt.subplots(figsize=(8, 6))
    sns.heatmap(correlation_data.corr(numeric_only=True), annot=True, fmt=".2f", cmap="vlag", center=0, ax=axis)
    axis.set(title="Hourly consumption and calendar feature correlations")
    figure.tight_layout()
    figure.savefig(graph_dir / "correlation_heatmap.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 4))
    period_means = hourly_mean.sort_values()
    colors = ["#2a9d8f" if hour in period_means.head(4).index else "#e76f51" for hour in period_means.index]
    axis.bar(period_means.index, period_means.values, color=colors)
    axis.set(title="Low and high consumption hours", xlabel="Hour of day", ylabel="Mean kWh")
    figure.tight_layout()
    figure.savefig(graph_dir / "high_low_periods.png", dpi=160)
    plt.close(figure)

    peak_hour = int(hourly_mean.idxmax())
    low_hour = int(hourly_mean.idxmin())
    peak_day = weekday_names[int(daily_mean.idxmax())]
    low_day = weekday_names[int(daily_mean.idxmin())]
    peak_month = int(monthly_mean.idxmax())
    low_month = int(monthly_mean.idxmin())
    observations = [
        f"The daily-mean timeline spans {hourly_kwh.index.min():%Y-%m-%d} to {hourly_kwh.index.max():%Y-%m-%d}; visible long-term movement should be interpreted alongside the dataset's single-household scope.",
        f"The highest mean hour is {peak_hour:02d}:00 ({hourly_mean.max():.3f} kWh); the lowest is {low_hour:02d}:00 ({hourly_mean.min():.3f} kWh).",
        f"The highest mean day of week is {peak_day} ({daily_mean.max():.3f} kWh); the lowest is {low_day} ({daily_mean.min():.3f} kWh).",
        f"By calendar month, the highest mean is month {peak_month} ({monthly_mean.max():.3f} kWh) and the lowest is month {low_month} ({monthly_mean.min():.3f} kWh); this combines seasons across years.",
        f"The hourly distribution has mean {hourly_kwh.mean():.3f} kWh, median {hourly_kwh.median():.3f} kWh, and 95th percentile {hourly_kwh.quantile(0.95):.3f} kWh; the histogram shows the observed skew and spread.",
        "The correlation heatmap reports Pearson correlation for consumption and calendar indicators; these associations are descriptive and do not imply causal effects.",
        f"The high/low-period graph ranks hour-of-day means; the top hour is {peak_hour:02d}:00 and the bottom hour is {low_hour:02d}:00.",
    ]
    (graph_dir / "eda_observations.md").write_text(
        "# EDA observations\n\n" + "\n".join(f"- {item}" for item in observations) + "\n",
        encoding="utf-8",
    )
    return observations