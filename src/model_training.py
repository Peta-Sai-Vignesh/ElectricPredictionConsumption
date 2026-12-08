"""Chronological model training and time-aware hyperparameter selection."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.evaluation import calculate_metrics

MODEL_NAMES = {
    "linear_regression": "Linear Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}


def chronological_split(
    features: pd.DataFrame, target: pd.Series, target_times: pd.DatetimeIndex
) -> dict[str, object]:
    first = int(len(features) * 0.70)
    second = int(len(features) * 0.85)
    if first < 3 or second <= first or len(features) - second < 1:
        raise ValueError("Not enough supervised rows for a 70/15/15 chronological split.")
    return {
        "X_train": features.iloc[:first],
        "y_train": target.iloc[:first],
        "train_times": target_times[:first],
        "X_validation": features.iloc[first:second],
        "y_validation": target.iloc[first:second],
        "validation_times": target_times[first:second],
        "X_test": features.iloc[second:],
        "y_test": target.iloc[second:],
        "test_times": target_times[second:],
    }


def _tuned_estimator(name: str, X_train: pd.DataFrame, y_train: pd.Series):
    folds = TimeSeriesSplit(n_splits=3)
    if name == "linear_regression":
        estimator = make_pipeline(StandardScaler(), LinearRegression())
        estimator.fit(X_train, y_train)
        return estimator, {"selection": "no tunable hyperparameters"}
    if name == "random_forest":
        estimator = RandomForestRegressor(random_state=42, n_jobs=-1)
        parameters = {
            "n_estimators": [150],
            "max_features": [0.7, 1.0],
            "min_samples_leaf": [1, 3],
        }
    elif name == "xgboost":
        estimator = XGBRegressor(
            objective="reg:squarederror", random_state=42, tree_method="hist", n_jobs=4
        )
        parameters = {
            "n_estimators": [150, 300],
            "max_depth": [3, 5],
            "learning_rate": [0.05],
        }
    else:
        raise ValueError(f"Unsupported model: {name}")

    search = GridSearchCV(
        estimator,
        parameters,
        scoring="neg_mean_absolute_error",
        cv=folds,
        n_jobs=1,
        refit=True,
        verbose=0,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def train_and_compare(
    features: pd.DataFrame,
    target: pd.Series,
    target_times: pd.DatetimeIndex,
    model_dir: Path,
    persist_artifacts: bool = True,
) -> tuple[dict[str, object], pd.DataFrame, dict[str, object]]:
    split = chronological_split(features, target, target_times)
    if persist_artifacts:
        model_dir.mkdir(parents=True, exist_ok=True)
    fitted_models: dict[str, object] = {}
    prediction_series: dict[str, pd.Series] = {}
    rows: list[dict[str, float | str]] = []
    tuning: dict[str, object] = {}

    for name in MODEL_NAMES:
        model, parameters = _tuned_estimator(name, split["X_train"], split["y_train"])
        fitted_models[name] = model
        predictions = pd.Series(
            model.predict(split["X_validation"]),
            index=split["validation_times"],
            name=MODEL_NAMES[name],
        )
        prediction_series[name] = predictions
        rows.append({"model": MODEL_NAMES[name], **calculate_metrics(split["y_validation"], predictions)})
        tuning[name] = parameters
        if persist_artifacts:
            joblib.dump(model, model_dir / f"{name}.joblib")

    validation_metrics = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    best_display_name = str(validation_metrics.iloc[0]["model"])
    best_name = next(key for key, value in MODEL_NAMES.items() if value == best_display_name)
    best_model = fitted_models[best_name]
    test_predictions = pd.Series(
        best_model.predict(split["X_test"]), index=split["test_times"], name="prediction"
    )
    final_test_metrics = calculate_metrics(split["y_test"], test_predictions)

    metadata = {
        "best_model_key": best_name,
        "best_model_name": MODEL_NAMES[best_name],
        "best_validation_mae_kwh": float(validation_metrics.iloc[0]["MAE"]),
        "final_test_metrics": final_test_metrics,
        "tuning_parameters": tuning,
        "split_sizes": {
            "train": len(split["X_train"]),
            "validation": len(split["X_validation"]),
            "test": len(split["X_test"]),
        },
        "feature_columns": list(features.columns),
        "target": "next-hour electricity consumption (kWh)",
    }
    if persist_artifacts:
        joblib.dump(best_model, model_dir / "best_model.joblib")
        joblib.dump(metadata, model_dir / "model_metadata.joblib")
    return (
        {**fitted_models, "best": best_model},
        validation_metrics,
        {"split": split, "validation_predictions": prediction_series, "test_predictions": test_predictions, "metadata": metadata},
    )