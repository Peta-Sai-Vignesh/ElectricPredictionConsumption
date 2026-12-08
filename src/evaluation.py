"""Metrics and reproducible evaluation visualizations."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    mse = mean_squared_error(actual, predicted)
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "MSE": float(mse),
        "RMSE": float(mse**0.5),
        "R2": float(r2_score(actual, predicted)),
    }


def save_model_comparison(metrics: pd.DataFrame, graph_dir: Path) -> None:
    graph_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(graph_dir.parent / "model_comparison.csv", index=False)
    plot_data = metrics.melt(
        id_vars="model", value_vars=["MAE", "RMSE"],
        var_name="metric", value_name="error_kwh",
    )
    figure, axis = plt.subplots(figsize=(9, 5))
    sns.barplot(data=plot_data, x="model", y="error_kwh", hue="metric", ax=axis)
    axis.set(title="Validation error by model", xlabel="", ylabel="Error (kWh)")
    axis.tick_params(axis="x", rotation=12)
    figure.tight_layout()
    figure.savefig(graph_dir / "model_comparison.png", dpi=160)
    plt.close(figure)


def save_actual_vs_predicted(
    actual: pd.Series,
    predictions: dict[str, pd.Series],
    best_test_actual: pd.Series,
    best_test_prediction: pd.Series,
    graph_dir: Path,
) -> None:
    graph_dir.mkdir(parents=True, exist_ok=True)
    validation = pd.DataFrame({"actual": actual})
    for model_name, values in predictions.items():
        validation[model_name] = values
    validation.to_csv(graph_dir.parent / "validation_predictions.csv", index_label="timestamp")

    figure, axis = plt.subplots(figsize=(12, 5))
    validation.iloc[-24 * 7 :].plot(ax=axis, linewidth=1)
    axis.set(title="Validation: actual vs predicted (last 7 days)", ylabel="kWh", xlabel="")
    figure.tight_layout()
    figure.savefig(graph_dir / "validation_actual_vs_predicted.png", dpi=160)
    plt.close(figure)

    test_frame = pd.DataFrame({"actual": best_test_actual, "predicted": best_test_prediction})
    test_frame.to_csv(graph_dir.parent / "best_model_test_predictions.csv", index_label="timestamp")
    figure, axis = plt.subplots(figsize=(12, 5))
    test_frame.iloc[-24 * 7 :].plot(ax=axis, linewidth=1)
    axis.set(title="Final test: selected model (last 7 days)", ylabel="kWh", xlabel="")
    figure.tight_layout()
    figure.savefig(graph_dir / "best_model_test_actual_vs_predicted.png", dpi=160)
    plt.close(figure)